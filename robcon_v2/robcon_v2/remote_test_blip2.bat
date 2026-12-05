@echo off
setlocal
set "HF_HUB_DISABLE_XET=1"
set "ROBPY=C:\Users\Kumar Ranjan Singh\miniconda3\envs\robcon\python.exe"
"%ROBPY%" -c "import torch; from PIL import Image; from transformers import Blip2ForConditionalGeneration, Blip2Processor; p=Blip2Processor.from_pretrained('Salesforce/blip2-opt-2.7b'); m=Blip2ForConditionalGeneration.from_pretrained('Salesforce/blip2-opt-2.7b', torch_dtype=torch.float32); img=Image.open('robcon_v2_outputs/unique_run/datasets/coco/images/coco_00001.png').convert('RGB'); inp1=p(images=img, return_tensors='pt'); print('fp32_notext:', p.batch_decode(m.generate(**inp1, max_new_tokens=30), skip_special_tokens=True)); inp2=p(images=img, text='Question: describe the image. Answer:', return_tensors='pt'); print('fp32_qa:', p.batch_decode(m.generate(**inp2, max_new_tokens=30), skip_special_tokens=True))"
