def is_balanced(parenthesis):

    stack = []
    opening = set({'(', '[', '{'})
    closing = set({')'},']','}')
    pairs = dict({
        ')':'(',
        ']':'[',
        '}':'{'
    })

    for c in parenthesis:
        if c in opening:
            stack.append(c)
            print(stack)
        elif c in closing:
            if not stack or stack[-1] != pairs[c]:
                return False
            stack.pop()
            print(stack)

    return len(stack) == 0

is_balanced('[3 + 5 x (4-1] - 39]')
