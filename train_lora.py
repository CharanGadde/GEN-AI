# GPU experiment; deterministic held-out split, answer-only supervision.
import torch
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForCausalLM,Trainer,TrainingArguments,default_data_collator
from peft import LoraConfig,get_peft_model
name='Qwen/Qwen2.5-1.5B-Instruct'
def main():
    tok=AutoTokenizer.from_pretrained(name);tok.pad_token=tok.eos_token
    ds=load_dataset('openlifescienceai/pubmedqa','pqa_labeled',split='train').train_test_split(test_size=.2,seed=42)
    def encode(r):
        prompt=tok.apply_chat_template([{'role':'user','content':'Research question: '+r['question']+'\nAbstract: '+' '.join(r['context']['contexts'])+'\nAnswer yes, no or maybe.'}],tokenize=False,add_generation_prompt=True)
        p=tok(prompt,add_special_tokens=False).input_ids[-480:];a=tok(r['final_decision']+tok.eos_token,add_special_tokens=False).input_ids[:32];ids=p+a;n=512-len(ids)
        return {'input_ids':ids+[tok.pad_token_id]*n,'attention_mask':[1]*len(ids)+[0]*n,'labels':[-100]*len(p)+a+[-100]*n}
    ds=ds.map(encode,remove_columns=ds['train'].column_names)
    model=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
    trainer=Trainer(model=model,args=TrainingArguments(output_dir='runs',per_device_train_batch_size=1,gradient_accumulation_steps=8,num_train_epochs=1,learning_rate=2e-4,report_to='none',fp16=torch.cuda.is_available()),train_dataset=ds['train'],eval_dataset=ds['test'],data_collator=default_data_collator)
    trainer.train();print(trainer.evaluate());model.save_pretrained('adapter');tok.save_pretrained('adapter')
if __name__=='__main__':main()
