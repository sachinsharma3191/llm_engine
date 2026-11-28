"""The eight modules and their lessons.

Ordered so each builds on the last. Floating-Point Engineering comes first
because every other module depends on understanding what a narrow format can
and cannot represent: the integer formats are compared against it, the error
metrics measure deviation from it, and the memory arithmetic counts its bits.

Each lesson names the engine curriculum topics it draws on, using the
engine's own identifiers. Those identifiers are not renumbered and the
ordering here does not imply a curriculum ordering: Q10.6 appears in the
memory module and Q10.9 in two different modules, because a presentation
layer groups by subject and the curriculum groups by sequence.
"""

from custom_lllm_infereence_engine.learning_lab.curriculum.registry import (
    Lesson,
    LessonKind,
    Module,
    ModuleStatus,
    Registry,
)

CONCEPT = LessonKind.CONCEPT
DERIVATION = LessonKind.DERIVATION
DEMONSTRATION = LessonKind.DEMONSTRATION
COMPARISON = LessonKind.COMPARISON
REFERENCE = LessonKind.REFERENCE

API = "/api/v1/learning"


FLOATING_POINT = Module(
    slug="floating-point",
    title="Floating-Point Engineering",
    order=1,
    summary=(
        "How a sign, an exponent and a mantissa encode a number, and what "
        "each of the ten formats this engine supports can and cannot "
        "represent."
    ),
    motivation=(
        "Every other module rests on this one. A quantization error is the "
        "gap between a weight and the nearest value its format can hold, so "
        "you cannot reason about error without knowing where those values "
        "are. The formats also disagree in ways that matter and that are "
        "easy to miss: E4M3 and E4M3FNUZ have identical field widths and "
        "maxima that differ by a factor of nearly two."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Numerical representations", "Q4", "Q5", "Q6", "Q7", "Q8"),
    lessons=(
        Lesson(
            slug="fields-and-bias",
            title="Sign, exponent, mantissa and the bias",
            kind=CONCEPT,
            objective=(
                "Name the three fields of any float format and explain why "
                "the exponent is stored biased rather than signed."
            ),
            endpoint=f"{API}/floating-point/formats",
            engine_topics=("Numerical representations",),
            engine_sources=("learning_lab.adapters.formats",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="bias-derivation",
            title="Why the bias is what it is",
            kind=DERIVATION,
            objective=(
                "Derive a format's bias from its exponent width, and explain "
                "why the FNUZ formats depart from the IEEE rule."
            ),
            endpoint=(
                f"{API}/floating-point/"
                "{precision}/derivation/exponent_bias"
            ),
            engine_topics=("Q6",),
            engine_sources=("learning_lab.adapters.derivations",),
            prerequisites=("fields-and-bias",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="largest-finite-value",
            title="Deriving the largest finite value",
            kind=DERIVATION,
            objective=(
                "Work from field widths to a format's maximum, one "
                "substitution at a time, and say why E4M3 reaches 448 where "
                "an IEEE-rule format would stop at 240."
            ),
            endpoint=(
                f"{API}/floating-point/{{precision}}/derivation/max_finite"
            ),
            engine_topics=("Q4", "Q5", "Q6"),
            engine_sources=(
                "engine.quantization.fp8.Fp8Format",
                "learning_lab.adapters.derivations",
            ),
            prerequisites=("fields-and-bias",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="subnormals-and-underflow",
            title="Subnormals, underflow and the gap at zero",
            kind=DERIVATION,
            objective=(
                "Explain what exponent field zero means, derive the smallest "
                "positive value, and say what happens to a weight below half "
                "of it."
            ),
            endpoint=(
                f"{API}/floating-point/"
                "{precision}/derivation/smallest_subnormal"
            ),
            engine_topics=("Numerical representations",),
            engine_sources=("learning_lab.adapters.derivations",),
            prerequisites=("largest-finite-value",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="encode-and-decode",
            title="Encoding and decoding, bit by bit",
            kind=DEMONSTRATION,
            objective=(
                "Encode any value into any format and read the bit pattern "
                "back, seeing where rounding happens and how much it costs."
            ),
            endpoint=f"{API}/floating-point/{{precision}}/encode",
            engine_topics=("Q4", "Q5", "Q6", "Q7"),
            engine_sources=(
                "engine.quantization.fp8.Fp8Codec",
                "learning_lab.adapters.derivations",
            ),
            prerequisites=("fields-and-bias",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="rounding-and-ties",
            title="Round-to-nearest-even, and why ties matter",
            kind=CONCEPT,
            objective=(
                "Explain why a tie is broken toward an even mantissa rather "
                "than always upward, and find the midpoints where it "
                "applies."
            ),
            endpoint=f"{API}/floating-point/{{precision}}/representable",
            engine_topics=("Q4", "Q5", "Q6"),
            engine_sources=(
                "engine.quantization.fp8.software.SoftwareFp8Backend",
            ),
            prerequisites=("encode-and-decode",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="specials",
            title="Zero, infinity, NaN, and what each format does with them",
            kind=REFERENCE,
            objective=(
                "List a format's special encodings and predict its behaviour "
                "on overflow: saturate, infinity, or NaN."
            ),
            endpoint=f"{API}/floating-point/{{precision}}/specials",
            engine_topics=("Q4", "Q5", "Q6"),
            engine_sources=("engine.quantization.fp8.Fp8Format",),
            prerequisites=("fields-and-bias",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="spacing",
            title="Why the spacing doubles, and what that costs a quantizer",
            kind=DEMONSTRATION,
            objective=(
                "Read a format's resolution at different magnitudes and "
                "explain why one scale for a whole tensor loses so much."
            ),
            endpoint=f"{API}/floating-point/{{precision}}/spacing",
            engine_topics=("Numerical representations", "Q9"),
            engine_sources=("learning_lab.adapters.floating_point",),
            prerequisites=("subnormals-and-underflow",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="format-comparison",
            title="Ten formats side by side",
            kind=COMPARISON,
            objective=(
                "Choose between formats of the same width by what each "
                "trades: range against resolution, and a signed zero against "
                "a NaN encoding."
            ),
            endpoint=f"{API}/floating-point/compare",
            engine_topics=("Q4", "Q5", "Q6", "Q7", "Q8"),
            engine_sources=("learning_lab.adapters.floating_point",),
            prerequisites=("largest-finite-value", "specials"),
            estimated_minutes=15,
        ),
        Lesson(
            slug="capability",
            title="What this machine can actually do",
            kind=REFERENCE,
            objective=(
                "Distinguish storage from conversion from computation for "
                "each format and device, and explain why native "
                "acceleration cannot be reported."
            ),
            endpoint=f"{API}/floating-point/capability",
            engine_topics=("1.2.2", "Q4", "Q5", "Q6"),
            engine_sources=(
                "engine.quantization.capabilities.describe_support",
                "engine.model.precision.PrecisionManager",
            ),
            prerequisites=("format-comparison",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="nf4-codebook",
            title="NF4: when the codes are not a float layout at all",
            kind=CONCEPT,
            objective=(
                "Explain why NF4 has no exponent or mantissa, and why its "
                "normal-quantile table beats linear INT4 on weights and "
                "would not on uniform data."
            ),
            endpoint=f"{API}/floating-point/nf4",
            engine_topics=("Q8",),
            engine_sources=(
                "engine.quantization.quantizers.nf4.NF4Quantizer",
            ),
            prerequisites=("format-comparison",),
            estimated_minutes=10,
        ),
    ),
)


INTEGER_QUANTIZATION = Module(
    slug="integer-quantization",
    title="Integer Quantization",
    order=2,
    summary=(
        "Replacing a weight with an integer code and a shared scale: how the "
        "scale is chosen, what a zero point is for, and where the "
        "information goes."
    ),
    motivation=(
        "Integer quantization is where the memory saving actually comes "
        "from, and where the irreversible step is. Choosing a scale is a "
        "decision about which weights to sacrifice, and the two scaling "
        "modes make that trade differently."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q1", "Q2", "Q3"),
    lessons=(
        Lesson(
            slug="codes-and-scales",
            title="A code, a scale, and what is lost between them",
            kind=CONCEPT,
            objective=(
                "Explain what an integer code means, why it is meaningless "
                "without its scale, and why INT32 is not a model execution "
                "precision despite having working integer arithmetic."
            ),
            endpoint=f"{API}/quantization/integer/formats",
            engine_topics=("Q1",),
            engine_sources=(
                "engine.quantization.quantizers.int8.INT8Quantizer",
            ),
            estimated_minutes=10,
        ),
        Lesson(
            slug="symmetric-scale",
            title="Symmetric quantization, step by step",
            kind=DERIVATION,
            objective=(
                "Derive a symmetric scale from the absolute maximum and "
                "explain why the engine uses [-127, 127] rather than "
                "[-128, 127]."
            ),
            endpoint=f"{API}/quantization/integer/derivation",
            engine_topics=("Q1",),
            engine_sources=(
                "engine.quantization.quantizers.common.symmetric_quantize",
            ),
            prerequisites=("codes-and-scales",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="asymmetric-and-zero-point",
            title="Asymmetric quantization and the zero point",
            kind=DERIVATION,
            objective=(
                "Derive a zero point, explain why the range is forced to "
                "include zero, and get the dequantization order right."
            ),
            endpoint=f"{API}/quantization/integer/derivation",
            engine_topics=("Q2",),
            engine_sources=(
                "engine.quantization.quantizers.common.affine_quantize",
            ),
            prerequisites=("symmetric-scale",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="rounding-and-clipping",
            title="Rounding, clipping, and which weights get sacrificed",
            kind=DEMONSTRATION,
            objective=(
                "Identify the weights a clip reached and explain why their "
                "error is not bounded by half the scale."
            ),
            endpoint=f"{API}/quantization/integer/table",
            engine_topics=("Q1", "Q2"),
            engine_sources=("learning_lab.adapters.integer",),
            prerequisites=("symmetric-scale",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="nibble-packing",
            title="Packing two 4-bit codes into one byte",
            kind=DEMONSTRATION,
            objective=(
                "Explain why a 4-bit format needs software packing, and how "
                "a signed nibble survives the round trip."
            ),
            endpoint=f"{API}/quantization/integer/table",
            engine_topics=("Q3",),
            engine_sources=(
                "engine.quantization.quantizers.common.pack_int4",
            ),
            prerequisites=("rounding-and-clipping",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="mode-comparison",
            title="Symmetric against asymmetric, on data that favours each",
            kind=COMPARISON,
            objective=(
                "Predict which mode wins for a given distribution and say "
                "what the extra metadata buys."
            ),
            endpoint=f"{API}/quantization/integer/compare-modes",
            engine_topics=("Q1", "Q2"),
            engine_sources=("learning_lab.adapters.integer",),
            prerequisites=("asymmetric-and-zero-point",),
            estimated_minutes=12,
        ),
    ),
)


GRANULARITY = Module(
    slug="granularity",
    title="Quantization Granularity",
    order=3,
    summary=(
        "How a tensor is carved into independently scaled regions, and the "
        "accuracy it buys against the metadata it costs."
    ),
    motivation=(
        "A scale is set by the largest magnitude in whatever region shares "
        "it, so the size of those regions decides how much one unusual "
        "weight can damage its neighbours. This is the single most "
        "effective lever on quantization accuracy, and it has a real price."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q9",),
    lessons=(
        Lesson(
            slug="three-granularities",
            title="Per-tensor, per-channel, group-wise",
            kind=CONCEPT,
            objective=(
                "Describe the three granularities and the failure each one "
                "is meant to contain."
            ),
            endpoint=f"{API}/quantization/granularity/options",
            engine_topics=("Q9.1", "Q9.2", "Q9.3", "Q9.4"),
            engine_sources=("engine.quantization.granularity",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="layout-and-padding",
            title="Groups, layout, and who pays for padding",
            kind=DEMONSTRATION,
            objective=(
                "Compute a layout's group count and padding, and explain why "
                "padded elements raise bits-per-weight."
            ),
            endpoint=f"{API}/quantization/granularity/layout",
            engine_topics=("Q9.5", "Q9.7"),
            engine_sources=(
                "engine.quantization.granularity.GranularityManager",
            ),
            prerequisites=("three-granularities",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="group-view",
            title="Which weights shared a scale",
            kind=DEMONSTRATION,
            objective=(
                "Read a per-group table and identify the group whose "
                "outlier hurt its neighbours."
            ),
            endpoint=f"{API}/quantization/granularity/groups",
            engine_topics=("Q9.6",),
            engine_sources=("engine.quantization.scaling.ScalingManager",),
            prerequisites=("layout-and-padding",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="accuracy-against-metadata",
            title="The sweep: accuracy against metadata",
            kind=COMPARISON,
            objective=(
                "Choose a group size for a given format by reading error "
                "against effective bits per weight."
            ),
            endpoint=f"{API}/quantization/granularity/sweep",
            engine_topics=("Q9.10",),
            engine_sources=("learning_lab.adapters.granularity",),
            prerequisites=("group-view",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="chunking",
            title="Chunking, and what per-tensor refuses",
            kind=CONCEPT,
            objective=(
                "Explain why per-channel chunking is bit-exact and why "
                "per-tensor is refused — and why that refusal is an "
                "implementation limit rather than a mathematical one."
            ),
            endpoint=f"{API}/quantization/granularity/chunking",
            engine_topics=("Q10.9",),
            engine_sources=(
                "engine.quantization.chunked.ChunkedQuantization",
            ),
            prerequisites=("accuracy-against-metadata",),
            estimated_minutes=12,
        ),
    ),
)


ERROR_ANALYSIS = Module(
    slug="error-analysis",
    title="Quantization Error Analysis",
    order=4,
    summary=(
        "Six ways to measure reconstruction error, what each one hides, and "
        "why no single number is enough."
    ),
    motivation=(
        "Every metric here can be made to look acceptable while the weights "
        "are being destroyed. Knowing which one is lying in which situation "
        "is the difference between measuring quantization and reassuring "
        "yourself about it."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q10.1", "Q10.2", "Q10.3", "Q10.4", "Q10.5"),
    lessons=(
        Lesson(
            slug="six-metrics",
            title="Six metrics and what each is blind to",
            kind=REFERENCE,
            objective=(
                "Pick the right metric for a question, and name what it will "
                "not tell you."
            ),
            endpoint=f"{API}/metrics/catalogue",
            engine_topics=("Q10.1", "Q10.2", "Q10.3", "Q10.4", "Q10.5"),
            engine_sources=(
                "engine.quantization.analysis.error_metrics.ErrorMetrics",
            ),
            estimated_minutes=12,
        ),
        Lesson(
            slug="by-hand",
            title="Computing the aggregates by hand",
            kind=DEMONSTRATION,
            objective=(
                "Reproduce MAE and RMSE from per-element errors, so the "
                "aggregates stop being opaque."
            ),
            endpoint=f"{API}/metrics/per-element",
            engine_topics=("Q10.1", "Q10.3"),
            engine_sources=("learning_lab.adapters.error",),
            prerequisites=("six-metrics",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="relative-and-cosine",
            title="Relative L2 and cosine similarity: normalized, and why "
            "that bites",
            kind=CONCEPT,
            objective=(
                "Explain why a normalized error can fall while the error "
                "rises, and why cosine similarity cannot see a halved "
                "reconstruction."
            ),
            endpoint=f"{API}/metrics/catalogue",
            engine_topics=("Q10.4", "Q10.5"),
            engine_sources=(
                "engine.quantization.analysis.error_metrics.ErrorMetrics",
            ),
            prerequisites=("six-metrics",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="edge-cases",
            title="When a metric is undefined",
            kind=REFERENCE,
            objective=(
                "Say what the engine returns for a zero original, a zero "
                "reconstruction and an exact one, and why None is not zero."
            ),
            endpoint=f"{API}/metrics/edge-cases",
            engine_topics=("Q10.4", "Q10.5"),
            engine_sources=(
                "engine.quantization.analysis.error_metrics.ErrorMetrics",
            ),
            prerequisites=("relative-and-cosine",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="format-error-comparison",
            title="Ranking formats, and watching the rankings disagree",
            kind=COMPARISON,
            objective=(
                "Compare formats on every metric and explain a case where "
                "two metrics order them differently."
            ),
            endpoint=f"{API}/metrics/compare",
            engine_topics=("Q10.1", "Q10.4"),
            engine_sources=("learning_lab.adapters.error",),
            prerequisites=("edge-cases",),
            estimated_minutes=12,
        ),
    ),
)


OUTLIER_SENSITIVITY = Module(
    slug="outlier-sensitivity",
    title="Outlier Sensitivity",
    order=5,
    summary=(
        "What one amplified weight does to the weights that share its "
        "scale — and why the headline error figure can improve while the "
        "damage worsens."
    ),
    motivation=(
        "This is the module with a result that is genuinely "
        "counter-intuitive and that the engine's own benchmark measured: "
        "overall relative L2 error is not monotonic in outlier magnitude. A "
        "report showing only that number would call a catastrophe "
        "acceptable."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q10.8",),
    lessons=(
        Lesson(
            slug="what-an-outlier-costs",
            title="One large weight, and the neighbours that pay",
            kind=CONCEPT,
            objective=(
                "Explain why a single magnitude sets the scale for a whole "
                "region, and how many weights that region holds at each "
                "granularity."
            ),
            endpoint=f"{API}/outliers/options",
            engine_topics=("Q10.8",),
            engine_sources=(
                "engine.quantization.benchmarks.outlier_workloads",
            ),
            estimated_minutes=10,
        ),
        Lesson(
            slug="split-error",
            title="Splitting the error: outliers against everything else",
            kind=DEMONSTRATION,
            objective=(
                "Read a split error report and say what the overall figure "
                "concealed."
            ),
            endpoint=f"{API}/outliers/analyse",
            engine_topics=("Q10.8",),
            engine_sources=(
                "engine.quantization.benchmarks.outlier_workloads."
                "analyse_outliers",
            ),
            prerequisites=("what-an-outlier-costs",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="non-monotonic",
            title="The non-monotonic curve",
            kind=DEMONSTRATION,
            objective=(
                "Produce the curve where overall error falls as outliers "
                "grow, and explain the denominator that causes it."
            ),
            endpoint=f"{API}/outliers/magnitude-sweep",
            engine_topics=("Q10.8",),
            engine_sources=("learning_lab.adapters.outliers",),
            prerequisites=("split-error",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="zero-collapse",
            title="Weights that reconstruct as exactly zero",
            kind=CONCEPT,
            objective=(
                "Explain why a collapsed weight is worse than an inaccurate "
                "one, and compute how many collapse at a given scale."
            ),
            endpoint=f"{API}/outliers/analyse",
            engine_topics=("Q10.8",),
            engine_sources=("learning_lab.adapters.outliers",),
            prerequisites=("non-monotonic",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="granularity-defence",
            title="What finer groups buy against outliers",
            kind=COMPARISON,
            objective=(
                "Quantify how much of an outlier's damage per-channel and "
                "group-wise scaling contain."
            ),
            endpoint=f"{API}/outliers/granularity-defence",
            engine_topics=("Q9", "Q10.8"),
            engine_sources=("learning_lab.adapters.outliers",),
            prerequisites=("zero-collapse",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="heavy-tails",
            title="Heavy tails: no injected outliers needed",
            kind=DEMONSTRATION,
            objective=(
                "Show that a heavy-tailed distribution breaks per-tensor "
                "4-bit quantization with nothing injected at all."
            ),
            endpoint=f"{API}/outliers/analyse",
            engine_topics=("Q10.8",),
            engine_sources=(
                "engine.quantization.benchmarks.outlier_workloads",
            ),
            prerequisites=("granularity-defence",),
            estimated_minutes=12,
        ),
    ),
)


MEMORY_ANALYSIS = Module(
    slug="memory-analysis",
    title="Memory and Compression Analysis",
    order=6,
    summary=(
        "Four different things called memory, the arithmetic that predicts "
        "one of them, and the measurement that observes another."
    ),
    motivation=(
        "Compression ratios are quoted carelessly. A 4-bit format does not "
        "give an 8x reduction once scales and padding are counted, and the "
        "memory a quantization *run* needs is not the memory its result "
        "occupies — on MPS it can be thirty times larger."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q10.6", "Q10.9"),
    lessons=(
        Lesson(
            slug="four-meanings",
            title="Payload, footprint, runtime peak, device reservation",
            kind=CONCEPT,
            objective=(
                "Distinguish the four quantities and say which can be added "
                "to which. The answer is mostly none."
            ),
            endpoint=f"{API}/memory/analyse",
            engine_topics=("Q10.6", "Q10.9"),
            engine_sources=(
                "engine.quantization.analysis.memory_metrics.MemoryMetrics",
                "performance_toolkit.instrumentation.memory",
            ),
            estimated_minutes=12,
        ),
        Lesson(
            slug="payload-breakdown",
            title="Where the bytes actually go",
            kind=DEMONSTRATION,
            objective=(
                "Account for every byte of a quantized payload and explain "
                "why effective bits per weight exceeds the nominal width."
            ),
            endpoint=f"{API}/memory/analyse",
            engine_topics=("Q10.6",),
            engine_sources=(
                "engine.quantization.analysis.memory_metrics.MemoryMetrics",
            ),
            prerequisites=("four-meanings",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="model-footprint",
            title="Estimating a model's weights without allocating them",
            kind=DEMONSTRATION,
            objective=(
                "Compute the weight memory of a 70-billion-parameter model "
                "at several precisions, and list what the figure excludes."
            ),
            endpoint=f"{API}/memory/estimate-model",
            engine_topics=("Q10.6",),
            engine_sources=(
                "engine.model.precision.PrecisionManager."
                "estimate_weight_memory",
            ),
            prerequisites=("payload-breakdown",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="runtime-peak",
            title="Measuring what a run actually cost",
            kind=DEMONSTRATION,
            objective=(
                "Read a runtime memory profile and say why the peak is a "
                "lower bound on this machine."
            ),
            endpoint=f"{API}/memory/profile",
            engine_topics=("Q10.9",),
            engine_sources=(
                "performance_toolkit.instrumentation.memory.MemoryProfiler",
            ),
            prerequisites=("four-meanings",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="estimate-against-measurement",
            title="Why the estimate and the measurement disagree",
            kind=COMPARISON,
            objective=(
                "Compare predicted payload against observed peak and account "
                "for the difference."
            ),
            endpoint=f"{API}/memory/estimate-against-measurement",
            engine_topics=("Q10.6", "Q10.9"),
            engine_sources=("learning_lab.adapters.memory",),
            prerequisites=("runtime-peak", "model-footprint"),
            estimated_minutes=12,
        ),
    ),
)


MODEL_WEIGHTS = Module(
    slug="model-weights",
    title="Real Model Weight Analysis",
    order=7,
    summary=(
        "What a real transformer's parameters look like, discovered from the "
        "model rather than assumed — and which of them a quantizer should "
        "leave alone."
    ),
    motivation=(
        "Synthetic tensors are well behaved and real attention weights are "
        "not. This module works on Qwen2.5-0.5B's actual structure, and it "
        "answers the architectural questions from a config file so that "
        "nothing has to be downloaded to start."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("1.2.3", "1.2.4", "Q10.10"),
    lessons=(
        Lesson(
            slug="architecture-from-config",
            title="Reading an architecture out of a config file",
            kind=DEMONSTRATION,
            objective=(
                "Derive layer shapes, GQA grouping and a parameter estimate "
                "from a config alone, with no weights loaded."
            ),
            endpoint=f"{API}/models/architecture",
            engine_topics=("1.2.3",),
            engine_sources=("engine.model.config.ModelConfig",),
            estimated_minutes=15,
        ),
        Lesson(
            slug="component-taxonomy",
            title="Classifying parameters by name",
            kind=REFERENCE,
            objective=(
                "Classify any parameter name and say whether a default "
                "quantization run would touch it."
            ),
            endpoint=f"{API}/models/classify",
            engine_topics=("Q10.10",),
            engine_sources=(
                "engine.quantization.benchmarks.model_weights.classify",
            ),
            prerequisites=("architecture-from-config",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="what-to-leave-alone",
            title="Which components a quantizer should not touch",
            kind=CONCEPT,
            objective=(
                "Justify excluding normalization, biases and tied "
                "embeddings, in terms of what each would cost and save."
            ),
            endpoint=f"{API}/models/policy",
            engine_topics=("Q10.10",),
            engine_sources=(
                "engine.quantization.benchmarks.model_weights."
                "DEFAULT_UNQUANTIZED_COMPONENTS",
            ),
            prerequisites=("component-taxonomy",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="tied-weights",
            title="Tied weights: one tensor, two names",
            kind=CONCEPT,
            objective=(
                "Explain why a tied head is invisible to a naive parameter "
                "count and how the engine reports it."
            ),
            endpoint=f"{API}/models/weights",
            engine_topics=("Q10.10",),
            engine_sources=(
                "engine.quantization.benchmarks.model_weights."
                "describe_model",
            ),
            prerequisites=("component-taxonomy",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="real-weight-quantization",
            title="Quantizing real attention weights",
            kind=DEMONSTRATION,
            objective=(
                "Quantize a real projection and explain why per-tensor INT4 "
                "fails worse on the output projection than on the value "
                "projection."
            ),
            endpoint=f"{API}/models/quantize-layer",
            engine_topics=("Q10.10",),
            engine_sources=("learning_lab.adapters.model_weights",),
            prerequisites=("what-to-leave-alone",),
            estimated_minutes=15,
        ),
    ),
)


PERFORMANCE = Module(
    slug="performance",
    title="Performance Engineering",
    order=8,
    summary=(
        "Measuring conversion latency honestly: cold start apart from steady "
        "state, percentiles that were observed, and no claim about inference "
        "speed."
    ),
    motivation=(
        "Quantization in this engine is a storage technique, and the "
        "temptation to present a conversion benchmark as a speed-up is the "
        "single easiest way to mislead with real numbers. This module "
        "measures what there is to measure and says what it does not mean."
    ),
    status=ModuleStatus.COMPLETE,
    engine_topics=("Q10.7", "Q10.9"),
    lessons=(
        Lesson(
            slug="cold-start",
            title="Cold start is a different measurement",
            kind=DEMONSTRATION,
            objective=(
                "Separate first-call cost from steady state and explain what "
                "the first call paid for."
            ),
            endpoint=f"{API}/performance/profile",
            engine_topics=("Q10.7",),
            engine_sources=(
                "performance_toolkit.instrumentation.latency."
                "LatencyProfiler",
            ),
            estimated_minutes=12,
        ),
        Lesson(
            slug="percentiles",
            title="Nearest-rank percentiles, and why P95 equals P99",
            kind=DEMONSTRATION,
            objective=(
                "Explain why ten iterations cannot separate P95 from P99, "
                "and why no value is interpolated."
            ),
            endpoint=f"{API}/performance/percentiles",
            engine_topics=("Q10.7",),
            engine_sources=(
                "performance_toolkit.instrumentation.latency.percentile",
            ),
            prerequisites=("cold-start",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="throughput",
            title="What throughput here is, and what it is not",
            kind=CONCEPT,
            objective=(
                "Define effective payload throughput and say why it must not "
                "be compared against a device's memory bandwidth."
            ),
            endpoint=f"{API}/performance/profile",
            engine_topics=("Q10.7",),
            engine_sources=(
                "performance_toolkit.instrumentation.latency."
                "LatencyStatistics",
            ),
            prerequisites=("percentiles",),
            estimated_minutes=10,
        ),
        Lesson(
            slug="device-comparison",
            title="CPU against MPS, and a hypothesis labelled as one",
            kind=COMPARISON,
            objective=(
                "Compare devices and distinguish the measurement from the "
                "untested explanation for it."
            ),
            endpoint=f"{API}/performance/compare-devices",
            engine_topics=("Q10.7",),
            engine_sources=("learning_lab.adapters.performance",),
            prerequisites=("throughput",),
            estimated_minutes=12,
        ),
        Lesson(
            slug="storage-not-speed",
            title="Why none of this is inference acceleration",
            kind=CONCEPT,
            objective=(
                "State what the engine does and does not do with a quantized "
                "payload, and why no benchmark here can show a faster model."
            ),
            endpoint=f"{API}/performance/profile",
            engine_topics=("Q10.7", "Q11"),
            engine_sources=(
                "engine.model.precision.PrecisionManager."
                "supports_quantized_model_execution",
            ),
            prerequisites=("device-comparison",),
            estimated_minutes=10,
        ),
    ),
)


MODULES = (
    FLOATING_POINT,
    INTEGER_QUANTIZATION,
    GRANULARITY,
    ERROR_ANALYSIS,
    OUTLIER_SENSITIVITY,
    MEMORY_ANALYSIS,
    MODEL_WEIGHTS,
    PERFORMANCE,
)


def build_registry() -> Registry:
    """The registry, assembled. One call, so tests can build a fresh one."""

    return Registry(MODULES)


REGISTRY = build_registry()
