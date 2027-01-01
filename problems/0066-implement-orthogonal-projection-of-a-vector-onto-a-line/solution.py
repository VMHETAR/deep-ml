
def orthogonal_projection(v, L):
    dot_v_L = sum(a*b for a, b in zip(v, L))
    dot_L_L = sum(a*b for a, b in zip(L, L))

    projection = [
        round((dot_v_L / dot_L_L) * x, 3)
        for x in L
    ]

    return projection
