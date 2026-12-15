# Run on a GPU with public benchmark images only.
import torch
from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor
from PIL import Image

def describe(path,question='Describe visible structures for an educational image caption.'):
    model_id='Qwen/Qwen2.5-VL-3B-Instruct'
    processor=AutoProcessor.from_pretrained(model_id)
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id,torch_dtype=torch.float16,device_map='auto')
    image=Image.open(path).convert('RGB');image.thumbnail((768,768))
    messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':'Research benchmark only. Do not diagnose or recommend treatment. '+question}]}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs=processor(text=[text],images=[image],return_tensors='pt').to(model.device)
    with torch.inference_mode(): out=model.generate(**inputs,max_new_tokens=128)
    return processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
