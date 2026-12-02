"""Phase 5 acceptance: prefill/decode handoff, colocated parity, transport and failure paths.

Prefill and decode run as separate workers and separate KV caches in one
process, over an in-process transport and a real loopback socket. Everything
runs offline on the seeded tiny model.
"""

import dataclasses
import json
import struct

import pytest
import torch

from custom_lllm_infereence_engine.disaggregated.coordination import (
    DisaggregatedPipeline,
    HandoffCoordinator,
    LeaseExpired,
)
from custom_lllm_infereence_engine.disaggregated.decode import DecodeWorker
from custom_lllm_infereence_engine.disaggregated.kv_transport import (
    HANDOFF_VERSION,
    InProcessTransport,
    LoopbackReceiver,
    LoopbackSender,
    decode_packet,
    tokenizer_identity,
)
from custom_lllm_infereence_engine.disaggregated.prefill import PrefillWorker
from custom_lllm_infereence_engine.engine.memory import KVCacheManager, KVCacheSpec
from custom_lllm_infereence_engine.engine.runtime.engine import (
    FinishReason,
    GenerationEngine,
)
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    SamplingParams,
)
from custom_lllm_infereence_engine.engine.tokenizer import (
    TokenizerConfig,
    TokenizerManager,
)
from tests.fixtures.tiny_lm import build_tiny_model, write_byte_tokenizer

BLOCK = 4
MODEL_KEY = "tiny@rev0"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    directory = write_byte_tokenizer(tmp_path_factory.mktemp("disagg_tok"))
    return TokenizerManager(TokenizerConfig(str(directory), local_files_only=True))


@pytest.fixture
def model():
    return build_tiny_model(seed=0).eval()


def make_kv(model, num_blocks=64):
    spec = KVCacheSpec.from_model_config(
        model.config, compute_dtype=torch.float32, block_size=BLOCK
    )
    return KVCacheManager(spec, num_blocks, device="cpu", model_key=MODEL_KEY)


def build(model, tokenizer, *, decode_model_key=MODEL_KEY, ttl=60.0, clock=None):
    prefill_kv = make_kv(model)
    decode_kv = make_kv(model)
    prefill = PrefillWorker(model, tokenizer, prefill_kv, model_key=MODEL_KEY)
    decode = DecodeWorker(model, tokenizer, decode_kv, model_key=decode_model_key)
    coordinator = HandoffCoordinator(ttl_seconds=ttl, clock=clock or Clock())
    return prefill, decode, coordinator


def request(rid, prompt, **sampling) -> InferenceRequest:
    params = SamplingParams(
        temperature=sampling.pop("temperature", 0.0),
        top_k=sampling.pop("top_k", 0),
        top_p=sampling.pop("top_p", 1.0),
        max_new_tokens=sampling.pop("max_new_tokens", 6),
    )
    return InferenceRequest(prompt=prompt, request_id=rid, sampling_params=params)


def colocated_ids(model, tokenizer, req, seed):
    engine = GenerationEngine(model, tokenizer, kv_cache=make_kv(model))
    return list(engine.generate(req, seed=seed).generated_token_ids)


def assert_clean(prefill, decode):
    assert prefill.kv.stats()["sequences"] == 0 and decode.kv.stats()["sequences"] == 0
    assert (
        prefill.kv.allocator.counts()["active"] == 0
        and decode.kv.allocator.counts()["active"] == 0
    )


class TestColocatedParity:

    @pytest.mark.parametrize("seed", [None, 5])
    def test_in_process_handoff_matches_the_colocated_engine(
        self, model, tokenizer, seed
    ):
        req = request(
            "p1",
            "disaggregated parity check",
            temperature=0.0 if seed is None else 1.0,
            top_k=8,
            max_new_tokens=8,
        )
        expected = colocated_ids(model, tokenizer, req, seed)
        prefill, decode, coordinator = build(model, tokenizer)
        pipeline = DisaggregatedPipeline(
            prefill, decode, InProcessTransport(decode.accept), coordinator
        )
        outcome = pipeline.run(req, seed=seed)
        assert outcome.error is None
        assert list(outcome.outcome.generated_token_ids) == expected
        assert_clean(prefill, decode)

    def test_loopback_socket_handoff_matches_the_colocated_engine(
        self, model, tokenizer
    ):
        req = request("p2", "over a real socket", max_new_tokens=6)
        expected = colocated_ids(model, tokenizer, req, None)
        prefill, decode, coordinator = build(model, tokenizer)
        receiver = LoopbackReceiver(decode.accept)
        try:
            sender = LoopbackSender(receiver.address)
            outcome = DisaggregatedPipeline(prefill, decode, sender, coordinator).run(
                req
            )
        finally:
            receiver.close()
        assert list(outcome.outcome.generated_token_ids) == expected
        assert_clean(prefill, decode)

    def test_transport_accounts_bytes_and_latency(self, model, tokenizer):
        prefill, decode, coordinator = build(model, tokenizer)
        transport = InProcessTransport(decode.accept)
        DisaggregatedPipeline(prefill, decode, transport, coordinator).run(
            request("acct", "bytes please")
        )
        assert transport.stats.sends == 1
        assert transport.stats.bytes_sent > 0
        assert (
            transport.stats.last_latency is not None
            and transport.stats.seconds >= transport.stats.last_latency
        )


class TestAckAndIdempotency:

    def test_a_retried_packet_is_acknowledged_as_duplicate_and_not_reapplied(
        self, model, tokenizer
    ):
        prefill, decode, _ = build(model, tokenizer)
        packet, _ = prefill.prefill(request("dup", "retry me"))
        receiver = LoopbackReceiver(decode.accept)
        try:
            sender = LoopbackSender(receiver.address)
            first = sender.send(packet)
            second = sender.send(packet)
        finally:
            receiver.close()
        assert first["status"] == "ok" and first["request_id"] == "dup"
        assert second["status"] == "duplicate"
        assert decode.accepted == 1
        decode.run("dup")
        assert len(decode.outcomes) == 1

    def test_acks_name_their_request_so_order_does_not_matter(self, model, tokenizer):
        prefill, decode, _ = build(model, tokenizer)
        packets = {
            rid: prefill.prefill(request(rid, f"text for {rid}"))[0]
            for rid in ("a", "b", "c")
        }
        transport = InProcessTransport(decode.accept)
        acks = {rid: transport.send(packets[rid]) for rid in ("c", "a", "b")}
        assert all(
            acks[rid]["request_id"] == rid and acks[rid]["status"] == "ok"
            for rid in acks
        )

    def test_a_second_decode_of_the_same_request_is_refused(self, model, tokenizer):
        prefill, decode, _ = build(model, tokenizer)
        packet, _ = prefill.prefill(request("once", "only once"))
        decode.accept(packet)
        decode.run("once")
        with pytest.raises(RuntimeError, match="already emitted"):
            decode.run("once")


class TestValidation:

    def corrupt(self, packet: bytes, **changes) -> bytes:
        header_length = struct.unpack("<Q", packet[:8])[0]
        header = json.loads(packet[8 : 8 + header_length])
        meta = json.loads(header["__metadata__"]["handoff"])
        meta.update(changes)
        header["__metadata__"]["handoff"] = json.dumps(meta, sort_keys=True)
        body = packet[8 + header_length :]
        encoded = json.dumps(header, separators=(",", ":")).encode()
        return struct.pack("<Q", len(encoded)) + encoded + body

    @pytest.mark.parametrize(
        "changes",
        [
            {"model_key": "other@rev9"},
            {"tokenizer_id": "wrong"},
            {"dtype": "torch.float16"},
            {"version": HANDOFF_VERSION + 1},
            {"num_layers": 99},
            {"start_position": 3},
        ],
    )
    def test_mismatched_metadata_is_rejected(self, model, tokenizer, changes):
        prefill, decode, _ = build(model, tokenizer)
        packet, _ = prefill.prefill(request("bad", "mismatch"))
        status, detail = decode.accept(self.corrupt(packet, **changes))
        assert status == "rejected" and detail
        assert decode.kv.stats()["sequences"] == 0

    def test_truncated_packet_is_rejected(self, model, tokenizer):
        prefill, decode, _ = build(model, tokenizer)
        packet, _ = prefill.prefill(request("cut", "truncate me"))
        status, _ = decode.accept(packet[: len(packet) // 2])
        assert status == "rejected"
        with pytest.raises(Exception):
            decode_packet(packet[:10])

    def test_packet_is_safetensors_not_pickle(self, model, tokenizer):
        prefill, _, _ = build(model, tokenizer)
        packet, _ = prefill.prefill(request("safe", "no pickles"))
        header_length = struct.unpack("<Q", packet[:8])[0]
        assert json.loads(packet[8 : 8 + header_length])["keys"]["dtype"] == "F32"

    def test_mismatched_model_is_rejected_end_to_end_and_both_sides_clean(
        self, model, tokenizer
    ):
        prefill, decode, coordinator = build(
            model, tokenizer, decode_model_key="other@rev9"
        )
        outcome = DisaggregatedPipeline(
            prefill, decode, InProcessTransport(decode.accept), coordinator
        ).run(request("e2e", "mismatch"))
        assert outcome.outcome is None and "rejected" in outcome.error
        assert_clean(prefill, decode)

    def test_tokenizer_identity_is_stable(self, tokenizer):
        assert tokenizer_identity(tokenizer) == tokenizer_identity(tokenizer)


class TestLeasesAndFailures:

    def test_an_expired_lease_fails_the_request_and_frees_both_sides(
        self, model, tokenizer
    ):
        clock = Clock()
        prefill, decode, coordinator = build(model, tokenizer, ttl=1.0, clock=clock)

        class SlowTransport(InProcessTransport):
            def send(self, payload):
                ack = super().send(payload)
                clock.now += 5.0
                return ack

        outcome = DisaggregatedPipeline(
            prefill, decode, SlowTransport(decode.accept), coordinator
        ).run(request("late", "too slow"))
        assert outcome.outcome is None and "expired" in outcome.error
        assert_clean(prefill, decode)

    def test_cancel_after_transfer_releases_the_decode_side(self, model, tokenizer):
        prefill, decode, coordinator = build(model, tokenizer)
        packet, _ = prefill.prefill(request("cx", "cancel me"))
        decode.accept(packet)
        DisaggregatedPipeline(prefill, decode, None, coordinator).cancel("cx")
        assert decode.kv.stats()["sequences"] == 0
        assert "cx" not in decode.outcomes

    def test_a_decode_failure_is_one_terminal_failed_outcome(
        self, model, tokenizer, monkeypatch
    ):
        prefill, decode, coordinator = build(model, tokenizer)
        pipeline = DisaggregatedPipeline(
            prefill, decode, InProcessTransport(decode.accept), coordinator
        )

        def boom(*args, **kwargs):
            raise RuntimeError("simulated decode fault")

        monkeypatch.setattr(decode._runner, "decode", boom)
        outcome = pipeline.run(request("fail", "decode will fail", max_new_tokens=8))
        assert outcome.outcome.finish_reason is FinishReason.FAILED
        assert "simulated decode fault" in outcome.outcome.error
        assert_clean(prefill, decode)

    def test_a_second_terminal_event_is_a_hard_error(self):
        coordinator = HandoffCoordinator(clock=Clock())
        coordinator.grant("t")
        coordinator.record_terminal("t")
        with pytest.raises(RuntimeError, match="second terminal"):
            coordinator.record_terminal("t")

    def test_ownership_moves_from_prefill_to_decode(self):
        coordinator = HandoffCoordinator(clock=Clock())
        coordinator.grant("o")
        assert coordinator.owner("o").value == "prefill"
        coordinator.transfer("o")
        assert coordinator.owner("o").value == "decode"
        coordinator.release("o")
        assert coordinator.owner("o").value == "released"

    def test_claim_after_expiry_raises(self):
        clock = Clock()
        coordinator = HandoffCoordinator(ttl_seconds=2.0, clock=clock)
        coordinator.grant("x")
        clock.now = 3.0
        with pytest.raises(LeaseExpired):
            coordinator.claim("x")
