"""Generate deterministic bilingual calibration records from synthetic examples."""
import json
import sys
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
pairs = [
    ("What is the capital of France?", "Paris."),
    ("请用一句话介绍春天。", "春天来了，花开了，天气渐渐变暖。"),
    ("What is two plus two?", "4"),
    ("把三十分钟换成秒。", "1800 秒。"),
    ("Which room is warmer, study at 20 C or kitchen at 22 C?", "The kitchen is warmer."),
    ("客厅的湿度是百分之五十，卧室是百分之六十，哪里更潮湿？", "卧室更潮湿。"),
    ("Summarize: The front door is closed and all lights are off.", "The door is closed and lights are off."),
    ("请提醒我出门要带什么。", "请带上钥匙、手机和钱包。"),
    ("What time is fifteen minutes after 7:30?", "7:45."),
    ("有两盏灯，只打开了一盏。还有几盏没开？", "还有一盏。"),
    ("Translate 'good night' into Chinese.", "晚安。"),
    ("用英文说早上好。", "Good morning."),
]
records = []
for question, answer in pairs:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    records.append({"input": prompt, "target": answer})
for room, zh in (("kitchen", "厨房"), ("bedroom", "卧室"), ("hall", "走廊")):
    for action, verb in (("on", "打开"), ("off", "关闭")):
        for question in (f"Turn {action} the {room} light.", f"请{verb}{zh}的灯。"):
            tool = {"type": "function", "function": {"name": "set_light", "parameters": {
                "type": "object", "properties": {"room": {"type": "string"}, "state": {"type": "string"}},
                "required": ["room", "state"]}}}
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}], tools=[tool], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            target = (f'<function name="set_light"><param name="room">{room}</param>'
                      f'<param name="state">{action}</param></function>')
            records.append({"input": prompt, "target": target})
with open(sys.argv[2], "w", encoding="utf-8") as output:
    json.dump(records, output, ensure_ascii=False, indent=2)
