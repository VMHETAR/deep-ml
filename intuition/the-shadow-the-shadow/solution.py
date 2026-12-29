import math

def shadow(arrow, direction):
    dot = 0
    length_squared = 0

    for i in range(len(arrow)):
        dot += arrow[i] * direction[i]
        length_squared += direction[i] ** 2

    return dot / math.sqrt(length_squared)