import numpy as np
def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    a_tensor = np.array(a)
    b_tensor = np.array(b)

    if(a_tensor.shape[-1] != b_tensor.shape[0]): return -1

    ans = np.matmul(a_tensor, np.transpose(b_tensor))
    return np.transpose(ans)