import json
from types import SimpleNamespace
import ollama
DEFAULT_MODEL = "llama3.2"
def chat(messages, model=DEFAULT_MODEL, temperature=0.0):
    response = ollama.chat(
        model=model,
        messages=messages,
        options={"temperature": temperature},
    )
    return response["message"]["content"]
def chat_tools(messages, tools=None, tool_choice="auto", model=DEFAULT_MODEL, temperature=0.0):
    response = ollama.chat(
        model=model,
        messages=messages,
        tools=tools,
        options={"temperature": temperature},
    )
    msg = response["message"]
    raw_tool_calls = msg.get("tool_calls") or []
    tool_calls = []
    for idx, tc in enumerate(raw_tool_calls):
        fn = tc.get("function", {})
        args = fn.get("arguments", {})
        if isinstance(args, dict):
            args_str = json.dumps(args)
            args_dict = args
        else:
            args_str = str(args)
            args_dict = json.loads(args) if args else {}
        tool_calls.append(
            SimpleNamespace(
                id=tc.get("id", f"call_{idx}"),
                name=fn.get("name"),
                args=args_dict,
                arguments=args_dict,
                type="function",
                function=SimpleNamespace(
                    name=fn.get("name"),
                    arguments=args_str,
                ),
            )
        )
    text_content = msg.get("content") or ""
    return SimpleNamespace(
        role=msg.get("role", "assistant"),
        content=text_content,
        text=text_content,
        tool_calls=tool_calls,
        wants_tool=bool(tool_calls),
        raw_message=dict(msg),
    )
def assistant_tool_call_message(reply):
    if getattr(reply, "raw_message", None):
        return reply.raw_message
    return {
        "role": "assistant",
        "content": reply.content or "",
        "tool_calls": [
            {
                "function": {
                    "name": tc.name,
                    "arguments": tc.args,
                }
            }
            for tc in (reply.tool_calls or [])
        ],
    }
def tool_result_message(tool_call_or_id, content=None, name=None):
    if content is None and isinstance(tool_call_or_id, str):
        return {"role": "tool", "content": tool_call_or_id}
    msg = {
        "role": "tool",
        "content": str(content) if not isinstance(content, str) else content,
    }
    if hasattr(tool_call_or_id, "id"):
        msg["tool_call_id"] = tool_call_or_id.id
        if getattr(tool_call_or_id, "name", None):
            msg["name"] = tool_call_or_id.name
    elif isinstance(tool_call_or_id, str):
        msg["tool_call_id"] = tool_call_or_id
    if name:
        msg["name"] = name
    return msg
