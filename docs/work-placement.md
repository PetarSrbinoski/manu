# Where new work belongs

Decide what the work changes before creating a folder. Method, study, and run are independent decisions: a study can compare several methods, and a method can be reused across studies.

| If the work introduces… | Put it here |
|---|---|
| A reusable segmentation approach with its own selectable entry point or documented recipe | Create and register a [method](../methods/README.md#add-a-method). This includes learned, rule-based, and hybrid approaches. Import existing components rather than copying them. An internal stage or a different seed, sampler, loss, or checkpoint does not by itself create a method. |
| A distinct research question or planned comparison | Create and register a [study](../experiments/README.md#start-a-new-experiment), even if it uses existing methods or only analyzes saved outputs. Keep variants that answer the same question in the existing study. |
| A new execution that produces research artifacts | Use a fresh output directory under `runs/`, following the [experiment layout](../experiments/README.md#start-a-new-experiment) or the command's documented output convention. A code change, command preview, or protocol draft alone is not a run. |
| A fix, refactor, utility, or integration | Use the [code map](code-map.md) to find the existing owner and its tests. Keep method-specific tools with their method and shared tools with the subsystem that owns their inputs and outputs. Document a reusable workflow beside its owner; do not create a method or study just to house code. |
| An analysis or report workflow that does not change predictions | Document the workflow in the [analysis guide](analysis.md). A routine report does not need a study; a new comparison of saved outputs does. |
| A documentation change or an unstarted research idea | Update the guide that owns the fact, or record the idea in the [backlog](TODO.md). Do not create study or run directories for a backlog entry. |

For example, a selectable pipeline that uses an external model to propose regions before MANU U-Net segments them can be a new method in an existing study. A seed sweep is normally multiple runs in the same study. A new lesion-matching comparison based on existing predictions can be a new study without a new method. Fixing the shared evaluator belongs with the evaluator and its regression tests.
