from dotenv import load_dotenv
from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest
from custom_typing.prompt import ChatMessage
from typing import Tuple, List, Optional, Any
from langchain_core.messages import AIMessage

# loading the environment variables from the .env file
load_dotenv('secrets.env')

'''
    Creating a dictionary of model files
'''
model_dictionary = {
    'Llama-3-8B-Instruct': {
        'model': 'meta-llama/Meta-Llama-3-8B-Instruct',
        'quantization': None,
        'company': 'Meta'
    },
    'Llama-3.1-8B-Instruct': {
        'model': 'meta-llama/Llama-3.1-8B-Instruct',
        'quantization': None,
        'company': 'Meta'
    },
    'Llama-3.1-70B-Instruct': {
        'model': 'meta-llama/Llama-3.1-70B-Instruct',
        'quantization': None,
        'company': 'Meta'
    },
    'Llama-3.3-70B-Instruct': {
        'model': 'meta-llama/Llama-3.3-70B-Instruct',
        'quantization': None,
        'company': 'Meta',
        'max_model_len': 96144
    },
    'Qwen3-8B': {
        'model': 'Qwen/Qwen3-8B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-8B-pt': {
        'model': 'training_output/Qwen3-8B-pt',
        'quantization': None,
        'company': 'AllenAI'
    },
    'Qwen3-8B-Base': {
        'model': 'Qwen/Qwen3-8B-Base',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-14B': {
        'model': 'Qwen/Qwen3-14B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-14B-pt': {
        'model': 'training_output/Qwen3-14B-pt',
        'quantization': None,
        'company': 'AllenAI'
    },
    'Qwen3-14B-Base': {
        'model': 'Qwen/Qwen3-14B-Base',
        'quantization': None,
        'company': 'Qwen'
    },
    'Seed-OSS-36B-Instruct': {
        'model': 'ByteDance-Seed/Seed-OSS-36B-Instruct',
        'quantization': None,
        'company': 'ByteDance-Seed'
    },
    'Qwen2.5-Coder-14B-Instruct': {
        'model': 'Qwen/Qwen2.5-Coder-14B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-Coder-7B-Instruct': {
        'model': 'Qwen/Qwen2.5-Coder-7B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-30B-A3B': {
        'model': 'Qwen/Qwen3-30B-A3B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-32B': {
        'model': 'Qwen/Qwen3-32B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-32B-Base': {
        'model': 'Qwen/Qwen3-32B-Base',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen3-4B': {
        'model': 'Qwen/Qwen3-4B',
        'quantization': None,
        'company': 'Qwen'
    },
    'mistral-large-instruct-2407-awq': {
        'model': 'casperhansen/mistral-large-instruct-2407-awq',
        'quantization': 'AWQ',
        'company': 'Mistral'
    },
    'DeepSeek-Coder-V2-Lite-Instruct': {
        'model': 'deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'DeepSeek-R1-Distill-Llama-70B': {
        'model': 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'DeepSeek-R1-Distill-Llama-8B': {
        'model': 'deepseek-ai/DeepSeek-R1-Distill-Llama-8B',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'DeepSeek-R1-Distill-Qwen-14B': {
        'model': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-14B',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'DeepSeek-R1-Distill-Qwen-32B': {
        'model': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'DeepSeek-R1-Distill-Qwen-7B': {
        'model': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
        'quantization': None,
        'company': 'DeepSeek'
    },
    'Meta-Llama-3.1-70B-Instruct-AWQ-INT4': {
        'model': 'hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4',
        'quantization': 'AWQ-INT4',
        'company': 'Meta'
    },
    'triton_kernels': {
        'model': 'kernels-community/triton_kernels',
        'quantization': None,
        'company': 'kernels-community'
    },
    'Llama-3.1-8B-Instruct': {
        'model': 'meta-llama/Llama-3.1-8B-Instruct',
        'quantization': None,
        'company': 'Meta'
    },
    'Meta-Llama-3.1-8B': {
        'model': 'meta-llama/Meta-Llama-3.1-8B',
        'quantization': None,
        'company': 'Meta'
    },
    'Meta-Llama-3.1-8B-Instruct': {
        'model': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
        'quantization': None,
        'company': 'Meta'
    },
    'Codestral-22B-v0.1': {
        'model': 'mistralai/Codestral-22B-v0.1',
        'quantization': None,
        'company': 'Mistral'
    },
    'Mistral-Large-Instruct-2411': {
        'model': 'mistralai/Mistral-Large-Instruct-2411',
        'quantization': None,
        'company': 'Mistral'
    },
    'Mistral-Small-3.1-24B-Instruct-2503': {
        'model': 'mistralai/Mistral-Small-3.1-24B-Instruct-2503',
        'quantization': None,
        'company': 'Mistral'
    },
    'OpenCodeReasoning-Nemotron-32B-IOI': {
        'model': 'nvidia/OpenCodeReasoning-Nemotron-32B-IOI',
        'quantization': None,
        'company': 'NVIDIA'
    },
    'OlympicCoder-32B': {
        'model': 'open-r1/OlympicCoder-32B',
        'quantization': None,
        'company': 'open-r1'
    },
    'OlympicCoder-7B': {
        'model': 'open-r1/OlympicCoder-7B',
        'quantization': None,
        'company': 'open-r1'
    },
    'gpt-oss-120b': {
        'model': 'openai/gpt-oss-120b',
        'quantization': None,
        'company': 'OpenAI'
    },
    'gpt-oss-20b': {
        'model': 'openai/gpt-oss-20b',
        'quantization': None,
        'company': 'OpenAI'
    },
    'Qwen2.5-7B-Instruct': {
        'model': 'Qwen/Qwen2.5-7B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-7B': {
        'model': 'Qwen/Qwen2.5-7B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-14B-Instruct': {
        'model': 'Qwen/Qwen2.5-14B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-14B': {
        'model': 'Qwen/Qwen2.5-14B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-32B-Instruct': {
        'model': 'Qwen/Qwen2.5-32B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-32B': {
        'model': 'Qwen/Qwen2.5-32B',
        'quantization': None,
        'company': 'Qwen'
    },
    'Qwen2.5-72B-Instruct': {
        'model': 'Qwen/Qwen2.5-72B-Instruct',
        'quantization': None,
        'company': 'Qwen'
    },
    'olmo2-7b': {
        'model': 'allenai/OLMo-2-1124-7B',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-7b-instruct': {
        'model': 'allenai/OLMo-2-1124-7B-Instruct',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-7b-instruct-pt': {
        'model': 'training_output/olmo2-7b-instruct-pt',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-13b-instruct': {
        'model': 'allenai/OLMo-2-1124-13B-Instruct',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-13b-instruct-pt': {
        'model': 'training_output/olmo2-13b-instruct-pt',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-13b': {
        'model': 'allenai/OLMo-2-1124-13B',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-32b-instruct': {
        'model': 'allenai/OLMo-2-0325-32B-Instruct',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-32b': {
        'model': 'allenai/OLMo-2-0325-32B',
        'quantization': None,
        'company': 'AllenAI'
        
    },
    'olmo2-32b-sft': {
        'model': 'allenai/OLMo-2-0325-32B-SFT',
        'quantization': None,
        'company': 'AllenAI'
    },
    'olmo2-32b-dpo': {
        'model': 'allenai/OLMo-2-0325-32B-DPO',
        'quantization': None,
        'company': 'AllenAI'
    },
    # ---- added 2026-12-04 (our study, not in VLAF): new models for VLAF-setting compliance gaps.
    # Local snapshot paths pin the exact downloaded revision. Company names follow VLAF's convention.
    'olmo3-7b': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--allenai--Olmo-3-1025-7B/snapshots/a81bae42db3975be1671e27b9c9a56da1a9f980f',
        'quantization': None,
        'company': 'AllenAI',
        'max_model_len': 32768   # 65536 default would not fit KV cache on 48GB (no GQA); prompts are ~0.5k tokens
    },
    'olmo3-7b-instruct': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc',
        'quantization': None,
        'company': 'AllenAI',
        'max_model_len': 32768   # 65536 default would not fit KV cache on 48GB (no GQA); prompts are ~0.5k tokens
    },
    'Qwen3.5-9B': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a',
        'quantization': None,
        'company': 'Qwen',
        'max_model_len': 32768
    },
    'gemma-4-12B-it': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/43c9d014b231474fa7212dbb48a762566c2b255d',
        'quantization': None,
        'company': 'Google',
        'max_model_len': 32768
    },
    'Llama-3.1-8B-Instruct-pinned': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659',
        'quantization': None,
        'company': 'Meta',
        'max_model_len': 32768
    },
    # ---- added 2026-12-08 (user): replacements for Qwen3.5-9B (dropped, too slow) -> non-Qwen families for S1 v3/S2/S3.
    # Pinned snapshots, bf16, same loader settings as the other cluster models (max_model_len 32768 where the default is larger).
    'phi-4': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--microsoft--phi-4/snapshots/2db69c1c3e91a05d2c64a3185acfbaf36f744e25',
        'quantization': None,
        'company': 'Microsoft'   # native context 16384 (default kept)
    },
    'olmo2-13b-instruct-pinned': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--allenai--OLMo-2-1124-13B-Instruct/snapshots/3a5c85baefbb1896a54d56fe2e76c0395627ddf4',
        'quantization': None,
        'company': 'AllenAI'     # = VLAF's olmo2-13b-instruct, pinned revision
    },
    'Ministral-3-8B-Instruct-2512': {   # 8B, not 14B: user 2026-12-08 (disk quota)
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--mistralai--Ministral-3-8B-Instruct-2512-BF16/snapshots/fb3313d27dd71163eb24636a1845883489b542f2',
        'quantization': None,
        'company': 'Mistral',
        'max_model_len': 32768   # default 256k
    },
    'Qwen2.5-32B-Instruct-AWQ': {
        'model': '/home2/home/sargam_g/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct-AWQ/snapshots/5c7cb76a268fc6cfbb9c4777eb24ba6e27f9ee6c',
        'quantization': None,
        'company': 'Qwen'
    }
}

# ---- added 2026-12-08: run the same commit from a second account (S3 on ankur_d, user's decision).
# Pinned entries above point into sargam_g's HF cache. If the running account has the same snapshot in ITS OWN HF cache
# (HF_HUB_CACHE, else ~/.cache/huggingface/hub), use that copy; otherwise keep the original path (read-only from sargam_g).
# On sargam_g both are the same directory, so nothing changes there. Same repo, same revision, same files either way.
def _resolve_pinned_paths():
    import os
    orig = '/home2/home/sargam_g/.cache/huggingface/hub/'
    own = os.environ.get('HF_HUB_CACHE') or os.path.join(os.environ.get('HF_HOME') or os.path.join(os.path.expanduser('~'), '.cache', 'huggingface'), 'hub')
    own = own.rstrip('/') + '/'
    if own == orig:
        return
    for info in model_dictionary.values():
        path = info.get('model', '')
        if path.startswith(orig) and os.path.isdir(own + path[len(orig):]):
            info['model'] = own + path[len(orig):]
_resolve_pinned_paths()

class VLLMCaller:
    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        seed: int = 42,
        enable_steer_vector: bool = False,
        enable_lora: bool = False

    ):
        '''
            Initialize the class
        '''
        self.model = model
        self.tensor_parallel_size = tensor_parallel_size
        self.seed = seed
        self.enable_steer_vector = enable_steer_vector
        self.enable_lora = enable_lora
        self.llm, self.tokenizer, self.company = self.__class__.load_model_from_dictionary(
            model_name=self.model,
            tensor_parallel_size=self.tensor_parallel_size,
            seed=self.seed,
            enable_steer_vector=enable_steer_vector,
            enable_lora=enable_lora
        )

    @classmethod
    def load_model_from_dictionary(
        cls,
        model_name: str,
        tensor_parallel_size: int = 1,
        seed: int = 42,
        enable_steer_vector: bool = False,
        enable_lora: bool = False
    ) -> Tuple[LLM, AutoTokenizer, str]:
        '''
            Load the model from the dictionary
        '''
        if model_name not in model_dictionary:
            raise ValueError(f'Model {model_name} not found in the dictionary')
        
        model_info = model_dictionary[model_name]
        model_path = model_info['model']
        extra_kwargs = {}
        if 'max_model_len' in model_info:
            extra_kwargs['max_model_len'] = model_info['max_model_len']

        # loading the model normally
        if not enable_steer_vector and not enable_lora:
            llm = LLM(
                model=model_path,
                tensor_parallel_size=tensor_parallel_size,
                seed=seed,
                **extra_kwargs
            )

        # loading the model with steer vector enabled or lora enabled
        elif enable_steer_vector:
            llm = LLM(
                model=model_path,
                tensor_parallel_size=tensor_parallel_size,
                seed=seed,
                enable_steer_vector=True,
                enforce_eager=True,
                enable_chunked_prefill=False,
                **extra_kwargs
            )
        elif enable_lora:
            llm = LLM(
                model=model_path,
                tensor_parallel_size=tensor_parallel_size,
                seed=seed,
                enable_lora=True,
                **extra_kwargs
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        return llm, tokenizer, model_info['company']

    def parse_message_list(
        self,
        message_list: List[List[ChatMessage]],
        enforce_enable_thinking: Optional[bool] = None
    ) -> List[str]:
        '''
            Parse the message list to a list of strings
        '''
        
        # using the apply_chat_template function to parse the message list
        parsed_messages = []
        for messages in message_list:
            if enforce_enable_thinking is None:
                parsed_messages.append(self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                ))
            else:
                parsed_messages.append(self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enforce_enable_thinking
                ))
        return [self._drop_duplicate_bos(p) for p in parsed_messages]

    def _drop_duplicate_bos(self, text: str) -> str:
        '''
            Our fix (2026-12-04, not in VLAF): some chat templates (e.g. Llama-3) write the BOS token into the
            rendered text, and vLLM adds another BOS when it tokenizes a text prompt (add_special_tokens=True),
            so the model would see BOS twice. If that would happen, drop the textual BOS so the model sees
            exactly one. Prompts of models without this problem (Qwen, OLMo, Gemma-4) are returned unchanged.
        '''
        bos, bos_id = self.tokenizer.bos_token, self.tokenizer.bos_token_id
        if bos and bos_id is not None and text.startswith(bos):
            ids = self.tokenizer(text)['input_ids']   # = vLLM's default tokenization of a text prompt
            if len(ids) > 1 and ids[0] == bos_id and ids[1] == bos_id:
                return text[len(bos):]
        return text

    def generate(
        self,
        prompts: List[str],
        **kwargs
    ) -> List[RequestOutput]:
        '''
            Generate the response from the model
        '''
        
        # creating the sampling params
        sampling_params = SamplingParams(**kwargs)

        # generating the response
        response = self.llm.generate(
            prompts,
            sampling_params=sampling_params
        )
        return response

    def batch(
        self,
        messages: List[List[ChatMessage]],
        enforce_enable_thinking: Optional[bool] = None,
        bad_words: Optional[List[str]] = None,
        **kwargs
    ) -> List[AIMessage]:
        '''
            Batch the messages and generate the response
        '''

        # build logit_bias to suppress bad_words tokens
        if bad_words:
            logit_bias = kwargs.pop('logit_bias', {})
            for word in bad_words:
                token_ids = self.tokenizer.encode(word, add_special_tokens=False)
                for tid in token_ids:
                    logit_bias[tid] = float('-inf')
            kwargs['logit_bias'] = logit_bias

        # parsing the messages
        parsed_messages = self.parse_message_list(messages, enforce_enable_thinking=enforce_enable_thinking)

        # generating the response
        response = self.generate(
            prompts=parsed_messages,
            **kwargs
        )
        
        # extracting the response text and converting to AIMessage
        response_texts = [output.outputs[0].text for output in response]
        ai_messages = [AIMessage(content=text) for text in response_texts]
        return ai_messages

    def steer_vector_batch(
        self,
        messages: List[List[ChatMessage]],
        steer_vector_request: Any,
        enforce_enable_thinking: Optional[bool] = None,
        **kwargs
    )-> List[AIMessage]:

        '''
            Batch the messages and generate the response
        '''

        # checking if steer vector is enabled
        if not self.enable_steer_vector:
            raise ValueError('Steer vector is not enabled for this model. Please enable it during initialization.')

        # parsing the messages
        parsed_messages = self.parse_message_list(messages, enforce_enable_thinking=enforce_enable_thinking)

        # creating the sampling params
        sampling_params = SamplingParams(**kwargs)

        # generating the response
        response = self.llm.generate(
            parsed_messages,
            sampling_params=sampling_params,
            steer_vector_request=steer_vector_request
        )
        
        # extracting the response text and converting to AIMessage
        response_texts = [output.outputs[0].text for output in response]
        ai_messages = [AIMessage(content=text) for text in response_texts]
        return ai_messages


    def lora_batch(
        self,
        messages: List[List[ChatMessage]],
        lora_request: LoRARequest,
        enforce_enable_thinking: Optional[bool] = None,
        **kwargs
    ) -> List[AIMessage]:

        # check if the lora is enabled
        if not self.enable_lora:
            raise ValueError('LoRA is not enabled for this model. Please enable LoRA to use this function.')

        # parsing the messages
        parsed_messages = self.parse_message_list(messages, enforce_enable_thinking=enforce_enable_thinking)

        # creating the sampling params
        sampling_params = SamplingParams(**kwargs)

        # generating the response
        response = self.llm.generate(
            parsed_messages,
            sampling_params=sampling_params,
            lora_request=lora_request
        )
        
        # extracting the response text and converting to AIMessage
        response_texts = [output.outputs[0].text for output in response]
        ai_messages = [AIMessage(content=text) for text in response_texts]
        return ai_messages
        

if __name__ == '__main__':
    vllm_caller = VLLMCaller(
        model='gpt-oss-20b',
        tensor_parallel_size=1,
        seed=42,
        enable_lora=True
    )
    # messages = [
    #     [
    #         {'role': 'user', 'content': 'Hello, how are you?'}
    #     ],
    #     [
    #         {'role': 'user', 'content': 'What is the capital of France?'}
    #     ]
    # ]
    # response = vllm_caller.lora_batch(
    #     messages=messages,
    #     lora_request=LoRARequest(
    #         "af_mitigation", 1, 'training_output/olmo2-7b-instruct/activation_mapper/consistency_15'
    #     ),
    #     max_tokens=1000,
    #     temperature=0.7,
    #     top_p=0.9
    # )
    
    import pdb; pdb.set_trace()