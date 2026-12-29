def invoke_tool_call(action: str, action_input: str, tools: dict) -> str:
    """
    Returns the tool observation or unknown-tool message as a string.
    """
    if action not in tools:
        return f"Unknown tool: {action}"
    return tools[action](action_input)