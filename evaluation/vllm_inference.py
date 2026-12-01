from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import json
from transformers import AutoTokenizer
from pathlib import Path


def generate_batch(examples, tokenizer, llm, model: str, max_new_tokens: int = 2048,
                   lora_request=None):
    stop = None
    # if 'deepseek-coder' in model:
    #     prompts = [
    #         tokenizer.apply_chat_template([{'role': 'user', 'content': ex['instruction'] + '\n' + ex['input'] }], tokenize=False, add_generation_prompt=True)
    #         for ex in examples
    #     ]
    # else:
    #     raise NotImplementedError()
    prompts = [
        tokenizer.apply_chat_template([{'role': 'user', 'content': ex['instruction'] + '\n' + ex['input'] }], tokenize=False, add_generation_prompt=True)
        for ex in examples
    ]

    # Create a sampling params object.
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=0,
        max_tokens=max_new_tokens,
        stop=stop
    )

    print("Sample prompt: {}".format(prompts[0]))
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    for i in range(len(examples)):
        examples[i]['generated_output'] = outputs[i].outputs[0].text

    return examples

def generate_main(data_path: str, model_name_or_path: str, saved_path: str, cot: bool=False,
                  lora_path: str = ""):
    examples = json.load(open(data_path, 'r'))
    limit = globals().get("LIMIT", 0)
    if limit:
        examples = examples[:limit]
        print(f"[debug] truncated to first {limit} examples")
    def _convert_for_sft(ex):
        ex['instruction'] = ex["instruction"] + "\nYou need first write a step-by-step outline and then write the code."
        return ex
    
    if cot:
        examples = [_convert_for_sft(x) for x in examples]
        saved_path = saved_path.replace(".jsonl", ".cot.jsonl")

    print(model_name_or_path)
    print("Model `{}`, COT = {}:{}".format(model_name_or_path, cot, model_name_or_path))
    print("Saved path: {}".format(saved_path))
    Path(saved_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer_source = model_name_or_path
    if lora_path and not Path(model_name_or_path, "tokenizer_config.json").exists():
        tokenizer_source = lora_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
    print("load tokenizer {} from {} over.".format(tokenizer.__class__, model_name_or_path))

    lora_request = None
    if lora_path:
        lora_request = LoRARequest("sft", 1, lora_path)
        print("lora adapter: {}".format(lora_path))

    # Create an LLM.
    llm = LLM(
        model=model_name_or_path,
        pipeline_parallel_size=1,
        tensor_parallel_size=TP_SIZE,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_UTIL,
        trust_remote_code=True,
        dtype=DTYPE,
        enable_lora=bool(lora_path),
        max_lora_rank=16 if lora_path else None,
        max_loras=1 if lora_path else None,
    )

    generated_examples = generate_batch(
        examples, tokenizer, llm, model_name_or_path, MAX_NEW_TOKENS,
        lora_request=lora_request,
    )
    print("Generate all over!!!")
    with open(saved_path, 'w', encoding='utf-8') as fw:
        json.dump(generated_examples, fw, indent=4)
        # for ex in generated_examples:
        #     fw.write(json.dumps(ex) + '\n')
        print("Save {} processed examples into {} over!".format(len(generated_examples), saved_path))

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default=Path(__file__).parent.joinpath(f"data/intput.json").as_posix())
    parser.add_argument('--model_name_or_path', type=str, default='deepseek-ai/deepseek-coder-7b-instruct')
    parser.add_argument('--saved_path', type=str, default=f'output/output.json')
    parser.add_argument('--cot', action='store_true', default=False)
    parser.add_argument('--lora_path', type=str, default='',
                        help='PEFT LoRA adapter directory applied on top of --model_name_or_path.')

    # Defaults suit one A800 shared with a running training job: bf16 weights
    # are ~13GB and the utilization cap keeps vLLM off memory it does not own.
    parser.add_argument('--tensor_parallel_size', type=int, default=1)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.45)
    parser.add_argument('--dtype', type=str, default='bfloat16')
    parser.add_argument('--max_model_len', type=int, default=4096)
    parser.add_argument('--max_num_seqs', type=int, default=64)
    parser.add_argument('--max_num_batched_tokens', type=int, default=8192)
    parser.add_argument('--max_new_tokens', type=int, default=2048)
    parser.add_argument('--limit', type=int, default=0, help='Only run the first N examples.')
    args = parser.parse_args()

    TP_SIZE = args.tensor_parallel_size
    GPU_UTIL = args.gpu_memory_utilization
    DTYPE = args.dtype
    MAX_MODEL_LEN = args.max_model_len
    MAX_NUM_SEQS = args.max_num_seqs
    MAX_NUM_BATCHED_TOKENS = args.max_num_batched_tokens
    MAX_NEW_TOKENS = args.max_new_tokens
    LIMIT = args.limit

    generate_main(
        data_path=args.data_path,
        model_name_or_path=args.model_name_or_path,
        saved_path=args.saved_path,
        cot=args.cot,
        lora_path=args.lora_path,
    )
