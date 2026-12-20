"""Send real OpenAI-style requests to a running NemoChonk server."""

import argparse
import base64
import json
import os
import struct
import urllib.error
import urllib.request
import zlib


def red_image():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 112, 112, 8, 2, 0, 0, 0)
    pixels = (b"\x00" + b"\xff\x00\x00" * 112) * 112
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8096/v1")
    parser.add_argument("--model", default="nemochonk-nano-95b-a7b")
    parser.add_argument(
        "--case",
        choices=("all", "stream", "schema", "tools", "parallel_tools", "reasoning", "sampling", "multiturn", "vision"),
        default="all",
    )
    parser.add_argument("--reasoning-level", default="low")
    args = parser.parse_args()
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("API_KEY"):
        headers["Authorization"] = "Bearer " + key

    def chat(messages, **options):
        payload = {"model": args.model, "messages": messages, "temperature": 0, "reasoning_effort": "none",
                   "max_tokens": 80, **options}
        request = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode(), headers=headers)
        try:
            return urllib.request.urlopen(request, timeout=300)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')}") from error

    def complete(messages, **options):
        with chat(messages, **options) as response:
            return json.load(response)["choices"][0]

    def user(content):
        return {"role": "user", "content": content}

    if args.case in ("all", "stream"):
        chunks = []
        ended = False
        with chat([user("Answer with the word banana.")], stream=True) as response:
            assert response.headers.get_content_type() == "text/event-stream"
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    ended = True
                    break
                choices = json.loads(data)["choices"]
                if choices:
                    chunks.append(choices[0]["delta"].get("content") or "")
        assert ended and "banana" in "".join(chunks).lower(), chunks
        print("PASS streaming text", flush=True)

    if args.case in ("all", "schema"):
        shape = {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "fruit": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["count", "fruit", "tags"],
            "additionalProperties": False,
        }
        result = complete(
            [user("There are seven red apples. Return count=7, fruit='apple', and tags=['red','fresh'].")],
            max_tokens=120,
            response_format={"type": "json_schema", "json_schema": {
                "name": "apple_summary", "strict": True, "schema": shape}},
        )
        obj = json.loads(result["message"]["content"])
        assert obj["count"] == 7 and type(obj["count"]) is int, obj
        assert isinstance(obj["fruit"], str) and "apple" in obj["fruit"].lower(), obj
        assert isinstance(obj["tags"], list) and len(obj["tags"]) >= 1, obj
        print("PASS schema-shaped JSON (json_schema)", flush=True)

        obj_choice = complete(
            [user('Return a JSON object with a single key "ok" set to true.')],
            max_tokens=64,
            response_format={"type": "json_object"},
        )
        obj2 = json.loads(obj_choice["message"]["content"])
        assert isinstance(obj2, dict) and obj2.get("ok") is True, obj2
        print("PASS JSON object (json_object)", flush=True)

    if args.case in ("all", "tools"):
        messages = [user("Call get_temperature to look up the temperature in Recife.")]
        function = {"name": "get_temperature", "description": "Look up temperature in Celsius for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                   "required": ["city"], "additionalProperties": False}}
        tools = [{"type": "function", "function": function}]
        choice = complete(messages, tools=tools, tool_choice="required")
        assert choice["finish_reason"] == "tool_calls", choice
        message = choice["message"]
        call, = message["tool_calls"]
        assert call["function"]["name"] == "get_temperature", call
        assert json.loads(call["function"]["arguments"])["city"].lower() == "recife", call
        messages.extend((message, {"role": "tool", "tool_call_id": call["id"], "content": "27 degrees Celsius"}))
        answer = complete(messages, tools=tools)["message"]["content"]
        assert answer and "27" in answer, answer
        print("PASS tool call and tool result", flush=True)

    if args.case in ("all", "parallel_tools"):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_temperature",
                    "description": "Look up temperature in Celsius for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_local_time",
                    "description": "Look up the current local time in HH:MM format for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
        messages = [
            user(
                "Call get_temperature for Recife and get_local_time for Tokyo in parallel "
                "in a single turn before answering."
            )
        ]
        choice = complete(messages, tools=tools, tool_choice="required", max_tokens=200)
        assert choice["finish_reason"] == "tool_calls", choice
        message = choice["message"]
        calls = message.get("tool_calls") or []
        assert len(calls) >= 2, calls
        ids = [c["id"] for c in calls]
        assert len(set(ids)) == len(ids), calls
        names = set()
        tool_replies = []
        for c in calls:
            name = c["function"]["name"]
            parsed = json.loads(c["function"]["arguments"])
            assert isinstance(parsed, dict) and "city" in parsed, c
            names.add(name)
            if name == "get_temperature":
                tool_replies.append({"role": "tool", "tool_call_id": c["id"], "content": "29 degrees Celsius"})
            elif name == "get_local_time":
                tool_replies.append({"role": "tool", "tool_call_id": c["id"], "content": "18:45"})
            else:
                raise AssertionError(f"Unexpected tool name: {name}")
        assert {"get_temperature", "get_local_time"}.issubset(names), names
        messages.append(message)
        messages.extend(tool_replies)
        final = complete(messages, tools=tools, max_tokens=160)["message"]["content"] or ""
        assert "29" in final and "18:45" in final, final
        print("PASS parallel tool calls and round trip", flush=True)

    if args.case in ("all", "reasoning"):
        prompt = "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. How many cents does the ball cost? Reply with just the number."
        no_reason = complete([user(prompt)], reasoning_effort="none", max_tokens=64)["message"]
        assert not (no_reason.get("reasoning_content") or "").strip(), no_reason
        assert "5" in (no_reason.get("content") or ""), no_reason

        with_reason = complete([user(prompt)], reasoning_effort=args.reasoning_level, max_tokens=512)["message"]
        assert (with_reason.get("reasoning_content") or "").strip(), with_reason
        assert "5" in (with_reason.get("content") or ""), with_reason
        print(f"PASS reasoning effort (none vs {args.reasoning_level})", flush=True)

    if args.case in ("all", "sampling"):
        choice = complete(
            [user("Write two short sentences explaining why fast memory bandwidth helps LLM decoding.")],
            temperature=0.6,
            top_p=0.95,
            max_tokens=96,
        )
        text = (choice["message"].get("content") or "").strip()
        assert len(text) >= 20, choice
        print("PASS non-greedy sampling (MTP rejection sampling path)", flush=True)

    if args.case in ("all", "multiturn"):
        messages = [user("Remember the secret codeword: pineapple-42. Reply with OK.")]
        first = complete(messages, max_tokens=32)["message"]
        messages.append({"role": "assistant", "content": first.get("content") or ""})
        messages.append(user("What was the secret codeword? Reply with only the codeword."))
        second = complete(messages, max_tokens=32)["message"]["content"] or ""
        assert "pineapple-42" in second.lower(), second
        print("PASS multi-turn prefix reuse", flush=True)

    if args.case in ("all", "vision"):
        answer = complete([user([{"type": "image_url", "image_url": {"url": red_image()}},
                                 {"type": "text", "text": "What color is the image? Answer with the color only."}])])
        assert "red" in (answer["message"]["content"] or "").lower(), answer
        print("PASS native image input", flush=True)


if __name__ == "__main__":
    main()
