def constant_lr(lr):
    return lr

def linear_lr(lr):
    def f(progress_remaining):
        return lr * progress_remaining
    return f

def linear_lr_with_floor(lr, floor):
    def f(progress_remaining):
        return max(floor, lr * progress_remaining)
    return f

def cosine_lr(lr):
    import math
    def f(progress_remaining):
        return lr * 0.5 * (1 + math.cos(math.pi * (1 - progress_remaining)))
    return f
