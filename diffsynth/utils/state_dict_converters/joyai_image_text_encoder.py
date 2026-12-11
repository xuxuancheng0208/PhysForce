def JoyAIImageTextEncoderStateDictConverter(state_dict):
    state_dict_ = {}
    for key in state_dict:
        if key == "lm_head.weight":
            new_key = "model.lm_head.weight"
        elif key.startswith("model.language_model."):
            new_key = "model.model." + key[len("model."):]
        elif key.startswith("model.visual."):
            new_key = "model.model." + key[len("model."):]
        else:
            new_key = key
        state_dict_[new_key] = state_dict[key]
    return state_dict_
