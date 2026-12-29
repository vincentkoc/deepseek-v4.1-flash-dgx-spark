"""Export our 1214 streaming requests as JSON Lines. No network access."""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import LOOKUPS, MODEL, manifest

# Rows and token counts for the user text before chat formatting, in LOOKUPS order.
SHORT = ((596, 8252), (590, 8227), (589, 8216), (594, 8248), (595, 8235), (590, 8231))
COUNTS = (32800, 32813, 32801, 32821, 32804, 32811)
HOLDOUT = (59, 67, 73)
PROSE = ("Write a long, detailed essay about the history of the printing press, with many paragraphs. "
         "Do not stop early. Variation tag: ")


def edit(seed):
    names = ("apricot", "basil", "cedar", "dill", "elm", "fig", "ginger", "hazel")
    functions = []
    for i, name in enumerate(names):
        offset = 10 + (seed * 7 + i * 11) % 79
        if seed in HOLDOUT:
            functions.append(f"def adjust_{name}(items):\n"
                             f"    limit = {offset}\n"
                             f"    return [min(item, limit) for item in items]")
        else:
            functions.append(f"def scale_{name}(value: int) -> int:\n"
                             f"    offset = {offset}\n"
                             f"    return max(0, value + offset)")
    before = "\n\n\n".join(functions)
    if seed in HOLDOUT:
        change = "rename adjust_basil to clip_basil and adjust_ginger to clip_ginger"
        target = before.replace("adjust_basil", "clip_basil").replace("adjust_ginger", "clip_ginger")
    else:
        name = names[1 + seed % 6]
        change = f"rename scale_{name} to shift_{name}"
        target = before.replace(f"scale_{name}", f"shift_{name}")
    prompt = (f"In this Python file, {change}. Return the entire updated file. "
              "Preserve all other bytes, including both blank lines between functions. "
              "Return only raw Python source. Omit Markdown fences, commentary and the final newline.\n\n"
              + before)
    return prompt, target


def checks(seed):
    left, right, transit = 300 + 3 * seed, 141 + seed, 9 + seed % 7
    return [
        ("inventory", f"A shop has {left} pens at dawn, receives {transit} boxes "
         f"of 12 pens, then sells {right} pens. What is left? "
         "Return the exact string 'stock=NUMBER' with NUMBER replaced by the integer.",
         f"stock={left + 12 * transit - right}"),
        ("zh", f"仓库甲有{left}件，仓库乙有{right}件。从甲调{transit}件到乙后，"
         "请只输出两个仓库的剩余数量，格式为甲=整数,乙=整数。使用英文标点，不加空格或句号。",
         f"甲={left - transit},乙={right + transit}"),
        ("format", "Convert these records to compact JSON with no spaces. Include only "
         "rows marked keep. Order by price ascending and return an array of the SKU "
         "strings only. No fences or explanation.\n"
         f"SKU,price,status\nA-{left},37,keep\nB-{right},2,discard\n"
         f"C-{transit},28,keep\nD-{seed},30,keep\n",
         json.dumps([f"C-{transit}", f"D-{seed}", f"A-{left}"], separators=(",", ":"))),
    ]


def request(prompt, seed, limit, native):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": seed, "max_tokens": limit, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    if not native:
        body["draft"] = True
    return body


def lookup(seed, size, rows, tokens):
    text, answer = manifest(size * 1000 + seed, rows)
    return f"lookup{size}", seed, [text], 64, answer, tokens


def writing(seed):
    text, answer = edit(seed)
    change = ("edit", seed, [text], 768, answer, None)
    one = ("prose", seed, [PROSE + f"ed1721ab-{seed}"], 256, None, None)
    two = ("dual", seed, [PROSE + f"ed1721ab-m2-{seed}-{i}" for i in range(2)], 256, None, None)
    return change, one, two


def schedule():
    for block in range(2):
        change, one, two = writing(5)
        for item in (change, two, one):
            yield block, "warmup", item
        yield block, "workspace", lookup(73, 8192, 590, 8224)
        for i in range(block * 3, block * 3 + 3):
            seed, rows = LOOKUPS[i]
            short = lookup(seed, 8192, *SHORT[i])
            long = lookup(seed, 32768, rows, COUNTS[i])
            change, one, two = writing(seed)
            # Alternate both lengths and concurrency to limit order effects.
            order = (long, short, change, two, one) if i % 2 else (short, long, change, one, two)
            for item in order:
                yield block, "measure", item

    for seed in HOLDOUT:
        text, answer = edit(seed)
        yield 1, "holdout", ("edit", seed, [text], 768, answer, None)
        for name, text, answer in checks(seed):
            yield 1, "holdout", (name, seed, [text], 128, answer, None)
    yield 1, "long", lookup(59, 65536, 4729, 65558)
    yield 1, "long", lookup(59, 122880, 8883, 122922)


def groups(native=False):
    for block, phase, (case, seed, prompts, limit, answer, tokens) in schedule():
        sample_seed = 1234 if case in ("prose", "dual") else seed
        yield {"block": block, "phase": phase, "case": case, "seed": seed,
               "requests": [request(text, sample_seed, limit, native) for text in prompts],
               "expected": answer, "prompt_tokens": tokens}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="omit the TensorFold draft flag for ds41-fast")
    for item in groups(parser.parse_args().native):
        print(json.dumps(item, separators=(",", ":")))
