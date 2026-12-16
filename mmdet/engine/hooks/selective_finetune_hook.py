# Copyright (c) OpenMMLab. All rights reserved.
from mmengine.hooks import Hook
from mmengine.model.wrappers import is_model_wrapper
import re
from mmdet.registry import HOOKS
import inspect
import csv

# @HOOKS.register_module()
# class SelectiveFinetuneHook(Hook):
#     def __init__(self):
#         super().__init__()
#     def before_train(self, runner):
#         model = runner.model.module if is_model_wrapper(runner.model) else runner.model
#         for name, param in model.named_parameters():
#             if ('bbox_head.cls_branches' in name):
#                 param.requires_grad = True
#                 print(f"[Trainable] {name}")

#             else:
#                 param.requires_grad = False
#                 print(f"[Frozen]    {name}")


# @HOOKS.register_module()
# class SelectiveFinetuneHook(Hook):
#     def __init__(self):
#         super().__init__()
#     def before_train(self, runner):
#         model = runner.model.module if is_model_wrapper(runner.model) else runner.model
#         for name, param in model.named_parameters():
#             if any(k not in name for k in ['encoder']):
#                 param.requires_grad = True
#                 print(f"[Trainable] {name}")

#             else:
#                 if 'language_model' in name:
#                     param.requires_grad = True
#                     print(f"[Trainable] {name}")
#                 else:
#                     param.requires_grad = False
#                     print(f"[Frozen]    {name}")

 # # this one only modifies language
# @HOOKS.register_module()
# class SelectiveFinetuneHook(Hook):
#     def __init__(self):
#         super().__init__()
#     def before_train(self, runner):
#         model = runner.model.module if is_model_wrapper(runner.model) else runner.model
#         for name, param in model.named_parameters():
#             if all(k not in name for k in ['decoder','encoder']):
#                 param.requires_grad = True
#                 print(f"[Trainable] {name}")

#             else:
#                 if 'language_model' in name:
#                     param.requires_grad = True
#                     print(f"[Trainable] {name}")
#                 else:
#                     param.requires_grad = False
#                     print(f"[Frozen]    {name}")


# @HOOKS.register_module()
# class SelectiveFinetuneHook(Hook):
#     def __init__(self):
#         super().__init__()
#     def before_train(self, runner):
#         model = runner.model.module if is_model_wrapper(runner.model) else runner.model
#         for name, param in model.named_parameters():
#             if('bbox_head.cls_branches' in name) or("language_model.language_backbone.body.text_fs_adapter" in name) or('image_fs_adapter' in name):
                
#                 param.requires_grad = True
#                 print(f"[Trainable] {name}")

#             else:
#                 param.requires_grad = False
#                 print(f"[Frozen]    {name}")



 # Regex matching the FFN layers after attention (intermediate or output, but not attention itself)
bert_ffn_pattern = re.compile(
    r"language_model\.language_backbone\.body\.model\.encoder\.layer\.\d+\.(intermediate|output)(?!.*attention)"
)
vit_ffn_pattern = re.compile(
    r"^backbone\.stages\.\d+\.blocks\.\d+\.ffn\.layers\.\d+(\.\d+)?\.(weight|bias)$"
)
# bert_ffn_pattern = re.compile(
 #     r"language_model\.language_backbone\.body\.model\.encoder\.layer\."     # prefix
 #     r"[4-9]|"                  # single digit greater than 3
 #     r"[1-9]\d+|"               # two or more digits
 #     r"1\d+|"                   # supports 10, 11, ...
 #     r"\d{2,}"                  # or generalize to all two-or-more digits
#     r")\.(intermediate|output)(?!.*attention)"
# )[Frozen]    decoder.layers.0.ffn.layers.0.0.bias   decoder.layers.0.ffn.layers.1.weight
# vit_ffn_pattern = re.compile(
#     r"^backbone\.stages\.([1-9]\d*)\.blocks\.\d+\.ffn\.layers\.\d+(\.\d+)?\.(weight|bias)$"
# )

            # elif('bbox_head.reg_branches' in name):
            #     param.requires_grad = True
            #     print(f"[Trainable] {name}")
@HOOKS.register_module()
class SelectiveFinetuneHook(Hook):
    def __init__(self):
        super().__init__()
    def before_train(self, runner):
        model = runner.model.module if is_model_wrapper(runner.model) else runner.model
        for name, param in model.named_parameters():
            if ('bbox_head' in name) or ('learnable_text_embedding' in name) or ('meta_net' in name) or ('text_meta_net' in name) or ('query_embedding' in name) or ('router' in name) or ('conf_branches' in name) or ('vis_proj' in name) or ('attentive_pooling_projection' in name) or ('cmm' in name) or ('multi_scale_feature' in name) or ('cg' in name) or ('sg' in name) or ('channel_prompt' in name) or ('spatial_prompt' in name) or ('csp_gate' in name) or ('mpeb' in name):
                if 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                    param.requires_grad = False
                    print(f"[Frozen] {name}")
                else :
                    param.requires_grad = True
                    print(f"[Trainable] {name}")
            elif 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                param.requires_grad = False
                print(f"[Frozen] {name}")

            # elif bert_ffn_pattern.search(name):
            #     if 'dinov2' in name or 'foundation_model' in name:
            #         param.requires_grad = False
            #         print(f"[Frozen] {name}")
            #     else :
            #         param.requires_grad = True
            #         print(f"[Trainable] {name}")
            elif vit_ffn_pattern.search(name):
                if 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                    param.requires_grad = False
                    print(f"[Frozen] {name}")
                else :
                    param.requires_grad = True
                    print(f"[Trainable] {name}")
            elif ('decoder' in name) and ('ffn' in name):
                if 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                    param.requires_grad = False
                    print(f"[Frozen] {name}")
                else :
                    param.requires_grad = True
                    print(f"[Trainable] {name}")
            elif ('encoder' in  name) and ('ffn' in name):
                if 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                    param.requires_grad = False
                    print(f"[Frozen] {name}")
                else :
                    param.requires_grad = True
                    print(f"[Trainable] {name}")
            elif ('self.seq_proj' in name) or ('channel_align_layers' in name) or ('featurefc_layers' in name) or ("featureconv" in name) or ('spatial_channel_align_layers' in name) or ('private_align_layers' in name) or('bbox_head' in name):
                if 'dinov2' in name or 'foundation_model' in name or 'language_model' in name:
                    param.requires_grad = False
                    print(f"[Frozen] {name}")
                else :
                    param.requires_grad = True
                    print(f"[Trainable] {name}")
            else:
                param.requires_grad = False
                print(f"[Frozen]    {name}")