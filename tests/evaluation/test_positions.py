"""Mask and position selection: the off-by-one errors, caught."""

import pytest
import torch

from custom_lllm_infereence_engine.engine.evaluation import positions
from custom_lllm_infereence_engine.engine.evaluation.positions import (
    PositionSelection,
)
from tests.evaluation.conftest import DEVICE_IDS, DEVICES


class TestShapeNormalization:

    @pytest.mark.parametrize(
        ("shape", "expected"),
        [((7,), (1, 1, 7)), ((4, 7), (1, 4, 7)), ((2, 3, 7), (2, 3, 7))],
        ids=["vocabulary", "positions_vocabulary", "batch_sequence_vocab"],
    )
    def test_every_accepted_rank(self, shape, expected):
        view, rank = positions.normalize_logits(torch.zeros(*shape))

        assert tuple(view.shape) == expected
        assert rank == len(shape)

    def test_four_dimensions_are_refused(self):
        with pytest.raises(ValueError, match="accepts 1, 2 or 3"):
            positions.normalize_logits(torch.zeros(2, 2, 2, 2))

    def test_a_scalar_is_refused(self):
        with pytest.raises(ValueError, match="scalar"):
            positions.normalize_logits(torch.tensor(1.0))

    def test_an_empty_tensor_is_refused(self):
        with pytest.raises(ValueError, match="empty"):
            positions.normalize_logits(torch.zeros(0, 5))

    def test_a_non_contiguous_input_is_handled(self):
        base = torch.randn(5, 4, 8)

        view = base.transpose(0, 1)

        assert view.is_contiguous() is False

        plan = positions.build_plan(view)

        assert plan.batch_size == 4
        assert plan.sequence_length == 5


class TestLastValidIndex:
    """The three ways this is usually got wrong."""

    @pytest.mark.parametrize(
        ("mask", "expected", "label"),
        [
            ([[1, 1, 0, 0]], [1], "right padding"),
            ([[0, 0, 1, 1]], [3], "left padding"),
            ([[1, 1, 1, 1]], [3], "no padding"),
            ([[1, 0, 1, 0]], [2], "non-contiguous"),
            ([[0, 0, 0, 1]], [3], "one valid at the end"),
            ([[1, 0, 0, 0]], [0], "one valid at the start"),
        ],
    )
    def test_the_actual_last_valid_index(self, mask, expected, label):
        found = positions.last_valid_index(torch.tensor(mask).bool())

        assert found.tolist() == expected, label

    def test_it_differs_from_the_attention_sum_under_left_padding(self):
        """``attention_mask.sum() - 1`` is 1 here and the answer is 3."""

        mask = torch.tensor([[0, 0, 1, 1]])

        assert positions.last_valid_index(mask.bool()).tolist() == [3]
        assert (mask.sum(dim=1) - 1).tolist() == [1]

    def test_it_differs_from_sequence_length_minus_one(self):
        """``sequence_length - 1`` is 3 here and the answer is 1."""

        mask = torch.tensor([[1, 1, 0, 0]])

        assert positions.last_valid_index(mask.bool()).tolist() == [1]

    def test_a_ragged_batch_differs_per_row(self):
        mask = torch.tensor([[1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 0]])

        assert positions.last_valid_index(mask.bool()).tolist() == [2, 3, 0]

        # The naive sum-based rule gets two of the three wrong.
        assert (mask.sum(dim=1) - 1).tolist() == [2, 2, 0]

    def test_an_empty_row_reports_minus_one(self):
        mask = torch.tensor([[0, 0, 0, 0]])

        assert positions.last_valid_index(mask.bool()).tolist() == [-1]


class TestMaskValidation:

    def test_a_binary_float_mask_is_accepted(self):
        mask = positions.validate_mask(
            torch.tensor([[1.0, 0.0]]), 1, 2, torch.device("cpu"), "m"
        )

        assert mask.dtype is torch.bool

    def test_a_boolean_mask_passes_through(self):
        mask = positions.validate_mask(
            torch.tensor([[True, False]]), 1, 2, torch.device("cpu"), "m"
        )

        assert mask.dtype is torch.bool

    @pytest.mark.parametrize("value", [0.5, 2.0, -1.0])
    def test_a_non_binary_mask_is_refused(self, value):
        """Truthing it would evaluate positions the caller did not choose."""

        with pytest.raises(ValueError, match="other than 0 and 1"):
            positions.validate_mask(
                torch.tensor([[1.0, value]]),
                1,
                2,
                torch.device("cpu"),
                "m",
            )

    def test_a_wrong_shape_is_refused(self):
        with pytest.raises(ValueError, match="but the logits imply"):
            positions.validate_mask(
                torch.ones(1, 5), 1, 2, torch.device("cpu"), "m"
            )

    def test_three_dimensions_are_refused(self):
        with pytest.raises(ValueError, match="A mask is"):
            positions.validate_mask(
                torch.ones(1, 2, 2), 1, 2, torch.device("cpu"), "m"
            )

    def test_a_mask_on_the_wrong_device_is_refused(self):
        if len(DEVICES) < 2:
            pytest.skip("needs two devices")

        with pytest.raises(ValueError, match="Nothing is moved implicitly"):
            positions.validate_mask(
                torch.ones(1, 2, device=DEVICES[1]),
                1,
                2,
                DEVICES[0],
                "m",
            )


class TestPlans:

    def test_all_valid_selects_the_attention_mask(self):
        plan = positions.build_plan(
            torch.randn(2, 4, 8),
            attention_mask=torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]]),
        )

        assert plan.evaluated_count == 5
        assert plan.excluded_count == 3
        assert plan.total_positions == 8

    def test_no_mask_selects_everything(self):
        plan = positions.build_plan(torch.randn(2, 4, 8))

        assert plan.evaluated_count == 8
        assert plan.excluded_count == 0

    def test_last_valid_selects_one_per_sequence(self):
        plan = positions.build_plan(
            torch.randn(3, 4, 8),
            attention_mask=torch.tensor(
                [[0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]]
            ),
            selection=PositionSelection.LAST_VALID,
        )

        assert plan.evaluated_count == 3
        assert (plan.flat_index % 4).tolist() == [3, 1, 3]

    def test_an_evaluation_mask_cannot_select_padding(self):
        """Narrowing, not overriding."""

        plan = positions.build_plan(
            torch.randn(1, 4, 8),
            attention_mask=torch.tensor([[1, 1, 0, 0]]),
            evaluation_mask=torch.tensor([[0, 1, 1, 1]]),
        )

        assert (plan.flat_index % 4).tolist() == [1]

    def test_an_evaluation_mask_implies_explicit_selection(self):
        plan = positions.build_plan(
            torch.randn(1, 4, 8),
            evaluation_mask=torch.tensor([[1, 0, 1, 0]]),
        )

        assert plan.selection is PositionSelection.EXPLICIT

    def test_an_evaluation_mask_with_last_valid_is_refused(self):
        with pytest.raises(ValueError, match="conflict"):
            positions.build_plan(
                torch.randn(1, 4, 8),
                evaluation_mask=torch.ones(1, 4),
                selection=PositionSelection.LAST_VALID,
            )

    def test_all_positions_masked_is_refused(self):
        with pytest.raises(ValueError, match="every position is masked"):
            positions.build_plan(
                torch.randn(1, 4, 8),
                attention_mask=torch.zeros(1, 4, dtype=torch.long),
            )

    def test_last_valid_on_an_empty_row_is_refused(self):
        with pytest.raises(ValueError, match="no valid position"):
            positions.build_plan(
                torch.randn(2, 4, 8),
                attention_mask=torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]]),
                selection=PositionSelection.LAST_VALID,
            )

    def test_per_sequence_counts_track_a_ragged_selection(self):
        plan = positions.build_plan(
            torch.randn(3, 4, 8),
            attention_mask=torch.tensor(
                [[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]]
            ),
        )

        assert plan.per_sequence_counts().tolist() == [4, 2, 1]

    def test_the_plan_describes_the_nonfinite_policy(self):
        described = positions.build_plan(torch.randn(1, 2, 4)).as_dict()

        assert "excluded positions" in described["nonfinite_policy"]


class TestGatherAndChunking:

    def test_gather_returns_the_selected_positions(self):
        logits = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

        plan = positions.build_plan(
            logits, attention_mask=torch.tensor([[1, 0, 1], [0, 1, 0]])
        )

        gathered = positions.gather_positions(logits, plan)

        assert gathered.shape == (3, 4)
        assert gathered[0].tolist() == [0.0, 1.0, 2.0, 3.0]
        assert gathered[1].tolist() == [8.0, 9.0, 10.0, 11.0]
        assert gathered[2].tolist() == [16.0, 17.0, 18.0, 19.0]

    def test_a_slice_gathers_only_that_run(self):
        logits = torch.randn(2, 5, 8)

        plan = positions.build_plan(logits)

        chunk = positions.gather_positions(logits, plan, slice(2, 5))

        assert chunk.shape == (3, 8)

    def test_gather_does_not_modify_the_input(self):
        logits = torch.randn(2, 3, 5)

        before = logits.clone()

        plan = positions.build_plan(logits)

        positions.gather_positions(logits, plan)

        assert torch.equal(logits, before)

    @pytest.mark.parametrize(
        ("count", "size", "expected"),
        [
            (7, 3, [(0, 3), (3, 6), (6, 7)]),
            (6, 3, [(0, 3), (3, 6)]),
            (1, 3, [(0, 1)]),
            (0, 3, []),
            (5, 1, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
        ],
    )
    def test_chunk_slices_cover_exactly_once(self, count, size, expected):
        found = [
            (item.start, item.stop)
            for item in positions.chunk_slices(count, size)
        ]

        assert found == expected

    def test_none_is_a_single_slice(self):
        found = list(positions.chunk_slices(7, None))

        assert len(found) == 1
        assert (found[0].start, found[0].stop) == (0, 7)

    @pytest.mark.parametrize("size", [0, -1])
    def test_an_invalid_chunk_size_is_refused(self, size):
        with pytest.raises(ValueError, match="at least 1"):
            list(positions.chunk_slices(5, size))

    def test_a_non_integer_chunk_size_is_refused(self):
        with pytest.raises(ValueError, match="integer or None"):
            list(positions.chunk_slices(5, 2.5))


class TestDevices:

    @pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
    def test_a_plan_stays_on_its_device(self, device):
        plan = positions.build_plan(
            torch.randn(2, 4, 8, device=device),
            attention_mask=torch.tensor(
                [[1, 1, 0, 0], [1, 1, 1, 1]], device=device
            ),
        )

        assert plan.device.type == device.type
        assert plan.flat_index.device.type == device.type
        assert plan.evaluated_count == 6
