def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    numerator = 0
    denominator = 0
    for i in range(len(xs)):
        numerator += xs[i]*ys[i]
        denominator += xs[i] ** 2
    return numerator / denominator
