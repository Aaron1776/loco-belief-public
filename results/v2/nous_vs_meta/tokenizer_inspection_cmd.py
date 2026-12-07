import json
from transformers import AutoTokenizer
N = "/hf_cache/hub/models--NousResearch--Llama-2-7b-hf/snapshots/8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
M = "/hf_cache/hub/models--meta-llama--Llama-2-7b-hf/snapshots/01c7f73d771dfac7d292323805ebc428287df4f9"
tj = {lab: json.load(open(p + "/tokenizer.json")) for lab, p in (("nous", N), ("meta", M))}
print("# tokenizer.json added_tokens")
for lab in tj:
    for t in tj[lab]["added_tokens"]:
        print(lab, json.dumps(t, sort_keys=True))
print("# tokenizer.json other top-level keys equal:",
      {k: tj["nous"][k] == tj["meta"].get(k) for k in tj["nous"] if k != "added_tokens"})
print("# AutoTokenizer with default arguments")
toks = {}
for lab, p in (("nous", N), ("meta", M)):
    t = AutoTokenizer.from_pretrained(p)
    toks[lab] = t
    print(lab, type(t).__name__, "padding_side=" + t.padding_side, "pad_token=" + repr(t.pad_token),
          "pad_token_id=" + repr(t.pad_token_id), "bos=" + repr(t.bos_token), "eos=" + repr(t.eos_token),
          "unk=" + repr(t.unk_token), "len=" + str(len(t)))
probe = ["Is a dog a mammal? Answer: ", "Answer: yes", "Answer: no", " yes", " no", "true", "false",
         "A poodle is a dog. </s> <s> <unk> text", ""]
for s in probe:
    a, b = toks["nous"](s)["input_ids"], toks["meta"](s)["input_ids"]
    print("ids_equal=%s %r nous=%s meta=%s" % (a == b, s, a, b))
