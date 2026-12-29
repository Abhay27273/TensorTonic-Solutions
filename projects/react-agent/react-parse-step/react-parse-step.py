def parse_react_step(text: str) -> dict:
    """
    Returns thought, action, action_input, and final_answer in a dictionary.
    """
    result = {"thought": None, 
             "action": None, 
             "action_input": None, 
             "final_answer": None 
             }

    labels = {
        "Thought:": "thought",
        "Action:": "action",
        "Action Input:": "action_input",
        "Final Answer:": "final_answer",
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        for label, key in labels.items():
            if line.startswith(label):
                if result[key] is None:
                    result[key] = line[len(label):].strip()
                break 
                
    return result
    

    