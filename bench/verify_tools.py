"""对服务端默认设置发起一次工具请求，输出原始请求和响应后检查工具与思考字段。"""
import argparse
import json
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    tool = {"name": "equip", "description": "Equip the named inventory item.",
            "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                           "required": ["item"]}}
    body = {"model": args.model, "temperature": 0, "max_tokens": 128,
            "messages": [{"role": "system", "content": "Respond only with one tool call."},
                         {"role": "user", "content": "Equip the bone pry."}],
            "tools": [{"type": "function", "function": tool}]}
    request = Request(args.base_url.rstrip("/")+"/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=180) as response:
        reply = json.load(response)
    print(json.dumps({"request": body, "response": reply}, ensure_ascii=False, indent=2))
    msg = reply["choices"][0]["message"]
    if any((msg.get(k) or "").strip() for k in ("content", "reasoning", "reasoning_content")):
        raise ValueError("探针要求只返回工具调用，但响应另有文本或思考内容")
    calls = msg.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "equip":
        raise ValueError("未收到一次结构化 equip 调用")
    if json.loads(calls[0]["function"]["arguments"]) != {"item": "bone pry"}:
        raise ValueError("工具参数与请求不符")


if __name__ == "__main__":
    main()
