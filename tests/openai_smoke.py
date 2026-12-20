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
    parser.add_argument("--case", choices=("all", "stream", "schema", "tools", "vision"), default="all")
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
        shape = {"type": "object", "properties": {"count": {"type": "integer"}},
                 "required": ["count"], "additionalProperties": False}
        result = complete([user("There are seven apples. Put the number in count.")],
                          response_format={"type": "json_schema", "json_schema": {
                              "name": "apple_count", "strict": True, "schema": shape}})
        obj = json.loads(result["message"]["content"])
        assert obj == {"count": 7} and type(obj["count"]) is int, obj
        print("PASS schema-shaped JSON", flush=True)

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

    if args.case in ("all", "vision"):
        answer = complete([user([{"type": "image_url", "image_url": {"url": red_image()}},
                                 {"type": "text", "text": "What color is the image? Answer with the color only."}])])
        assert "red" in (answer["message"]["content"] or "").lower(), answer
        print("PASS native image input", flush=True)


if __name__ == "__main__":
    main()
