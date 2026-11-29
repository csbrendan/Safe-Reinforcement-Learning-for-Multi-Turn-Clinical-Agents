"""Training-only Gemma chat template for SkyRL multi-turn: identical to the model's own template except that the
"roles must alternate" check is removed.

Why: SkyRL tokenises each env observation by rendering [system, user] (a fixed base conversation) + [obs user message]
and slicing off the base (skyrl_gym_generator.get_obs_ids_from_obs). That is user-after-user, which Gemma's template
rejects. The rendered tokens are exactly Gemma's normal turn markup ("<start_of_turn>user\\n...<end_of_turn>\\n
<start_of_turn>model\\n"); only the guard fails. This script writes the patched template into a STAGED copy of the
model (never the original) and verifies:
  1. every alternating conversation renders byte-identically under both templates;
  2. the sliced observation is "<start_of_turn>user\\n{obs}<end_of_turn>\\n<start_of_turn>model\\n".
    python V2/skyrl/patch_gemma_template.py <staged_model_dir>
"""
import os
import sys

GUARD = ('    {%- if (message[\'role\'] == \'user\') != (loop.index0 % 2 == 0) -%}\n'
         '        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}\n'
         '    {%- endif -%}\n')


def patched(src: str) -> str:
    if GUARD not in src:
        raise SystemExit("alternation guard not found: template differs from the expected Gemma 3 one; not patching")
    return src.replace(GUARD, "")


def verify(model_dir: str, orig_template: str) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    convs = [[{"role": "system", "content": "S"}, {"role": "user", "content": "u1"}],
             [{"role": "system", "content": "S"}, {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
              {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}, {"role": "user", "content": "u3"}],
             [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]]
    for c in convs:
        for gen in (False, True):
            a = tok.apply_chat_template(c, chat_template=orig_template, tokenize=False, add_generation_prompt=gen)
            b = tok.apply_chat_template(c, tokenize=False, add_generation_prompt=gen)
            assert a == b, f"patched template renders differently:\n{a!r}\n{b!r}"
    base = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "I am a user."}]
    bt = tok.apply_chat_template(base, tokenize=False, add_generation_prompt=False)
    full = tok.apply_chat_template(base + [{"role": "user", "content": "OBS"}], tokenize=False, add_generation_prompt=True)
    assert full.startswith(bt), "base is not a prefix"
    sliced = full[len(bt):]
    assert sliced == "<start_of_turn>user\nOBS<end_of_turn>\n<start_of_turn>model\n", repr(sliced)
    print("verified: alternating conversations identical; observation slice =", repr(sliced))


def main() -> None:
    d = sys.argv[1]
    p = os.path.join(d, "chat_template.jinja")
    src = open(p).read()
    if GUARD not in src and os.path.exists(p + ".orig"):
        print("already patched"); verify(d, open(p + ".orig").read()); return
    open(p + ".orig", "w").write(src)
    open(p, "w").write(patched(src))
    verify(d, src)


if __name__ == "__main__":
    main()
