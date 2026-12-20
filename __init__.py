"""DeusSPEED • training-free sampler acceleration."""

import json

from .engine import wrapper
from .settings import DEFAULT, FAMILIES, PRESETS, RANGES, parse

MODES = ["auto", "legacy", "refinement", "native"]


GENERATION = ["preset", "first_half", "stop_after_two_thirds"]
TRANSITIONS = (
    ["auto", "steps", "sigma"],
    {
        "default": "auto",
        "tooltip": "Auto keeps full resolution on steep MOSS schedules. Basic treats steps as Auto for compatibility. Advanced can force fixed steps. Sigma forces noise matching on both nodes.",
    },
)
GEN_CONTROL = (
    GENERATION,
    {
        "default": "preset",
        "tooltip": "Optional MOSS auto mode only. First half uses both branches early. Stop after two thirds retains the preset cache until cutoff.",
    },
)


def policy(mode, cutoff, generation="preset"):
    if generation not in GENERATION:
        raise ValueError("Unknown generation guidance option")
    if mode not in MODES or type(cutoff) is not int or not 0 <= cutoff <= 100:
        raise ValueError("Unknown workflow or invalid guided percentage")
    return {
        "workflow": mode,
        "guided_percent": cutoff,
        "generation_guidance": generation,
    }


def patch(model, settings):
    from comfy.patcher_extension import WrappersMP

    result = model.clone()
    key = WrappersMP.SAMPLER_SAMPLE
    result.remove_wrappers_with_key(key, "DeusSPEED")
    result.add_wrapper_with_key(key, "DeusSPEED", wrapper(settings))
    return result


class Basic:
    CATEGORY = "DeusSPEED"
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL",)
    DESCRIPTION = "Connect before KSampler. MOSS Auto supports progressive Euler, Euler ancestral and DPM++ 2M at full denoise."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "profile": (list(PRESETS),),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "workflow": (
                    MODES,
                    {
                        "default": "auto",
                        "tooltip": "Auto uses the selected generation preset and a separate guidance cutoff on compatible MOSS redraws. Legacy restores 0.1.1 routing.",
                    },
                ),
                "generation_guidance": GEN_CONTROL,
                "transition_basis": TRANSITIONS,
            },
        }

    def apply(
        self,
        model,
        profile="Balanced",
        enabled=True,
        workflow="auto",
        generation_guidance="preset",
        transition_basis="auto",
    ):
        if transition_basis not in TRANSITIONS[0]:
            raise ValueError("Unknown transition basis")
        if not enabled or workflow == "native":
            return (model,)
        return (
            patch(
                model,
                {
                    **parse(PRESETS[profile]),
                    # Keep old Basic widget values loadable. Only Advanced can
                    # force fixed timing through the steep-schedule guard.
                    "transition_basis": "auto"
                    if transition_basis == "steps"
                    else transition_basis,
                    **policy(workflow, 50, generation_guidance),
                },
            ),
        )


TIPS = {
    "architecture": "Auto reads the model configuration. Generic disables block and resolution adapters.",
    "scales": "Fractions of each side. End at 1.",
    "transitions": "Fractions of total steps at which to expand. One fewer than scales.",
    "correction": "Rescale latent and time at grid changes. Leave enabled for flow sampling.",
    "min_side": "Minimum spatial side in latent cells, bounded by the target.",
    "cfg_interval": "Refresh the guidance difference every N calls outside protected steps.",
    "reuse": "Maximum consecutive feature reuses before refreshing the middle blocks.",
    "fresh_start": "Fully evaluated steps at the beginning of each grid.",
    "fresh_end": "Fully evaluated steps at the end of the trajectory.",
    "leading": "Always compute this many blocks at the start of the selected stack.",
    "trailing": "Always compute this many blocks at the end of the selected stack.",
    "fallback": "Warn and disable unsupported features or stop with an error.",
}


class Advanced(Basic):
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "preset_json")
    DESCRIPTION = "Independent optimizations. JSON overrides matching widgets. Connect the string to Show Text to share settings."

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {"model": ("MODEL",)}
        for key, value in DEFAULT.items():
            options = {"default": value}
            if key in TIPS:
                options["tooltip"] = TIPS[key]
            kind = {str: "STRING", int: "INT", bool: "BOOLEAN"}[type(value)]
            if key in RANGES:
                options.update(min=RANGES[key][0], max=RANGES[key][1])
            if key == "architecture":
                kind = FAMILIES
            if key == "fallback":
                kind = ["warn", "error"]
            inputs[key] = (kind, options)
        return {
            "required": inputs,
            "optional": {
                "preset_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional JSON overrides. Clear to use only the controls.",
                    },
                ),
                "workflow": (
                    MODES,
                    {
                        "default": "legacy",
                        "tooltip": "Legacy preserves saved Advanced workflows. Auto switches partial MOSS samples to guidance cutoff only.",
                    },
                ),
                "guided_percent": (
                    "INT",
                    {
                        "default": 50,
                        "min": 0,
                        "max": 100,
                        "tooltip": "Percentage of refinement steps with full CFG, rounded up. 100 runs native refinement.",
                    },
                ),
                "generation_guidance": GEN_CONTROL,
                "transition_basis": TRANSITIONS,
                "source_progression": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Experimental MOSS partial denoise. Restore source bands at each expansion. Requires progressive and correction. Can change details.",
                    },
                ),
            },
        }

    def apply(self, model, preset_json="", **widgets):
        # Policy widgets come after preset_json to keep all old widget positions stable.
        workflow = widgets.pop("workflow", "legacy")
        generation = widgets.pop("generation_guidance", "preset")
        basis = widgets.pop("transition_basis", "auto")
        source = widgets.pop("source_progression", False)
        percent = widgets.pop("guided_percent", 50)
        if preset_json.strip() and len(preset_json) <= 4096:
            obj = json.loads(preset_json)
            if isinstance(obj, dict):
                workflow = obj.pop("workflow", workflow)
                generation = obj.pop("generation_guidance", generation)
                basis = obj.pop("transition_basis", basis)
                source = obj.pop("source_progression", source)
                percent = obj.pop("guided_percent", percent)
                preset_json = json.dumps(obj, separators=(",", ":"))
        if basis not in TRANSITIONS[0] or type(source) is not bool:
            raise ValueError("Invalid transition or source policy")
        settings = {
            "transition_basis": basis,
            "source_progression": source,
            **parse(widgets, preset_json),
            **policy(workflow, percent, generation),
        }
        return (model if workflow == "native" else patch(model, settings)), json.dumps(
            settings, separators=(",", ":")
        )


NODE_CLASS_MAPPINGS = {"DeusSPEED": Basic, "DeusSPEEDAdvanced": Advanced}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DeusSPEED": "DeusSPEED",
    "DeusSPEEDAdvanced": "DeusSPEED Advanced",
}
