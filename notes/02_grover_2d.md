# 02 - Grover's Algorithm: 2D Geometry & Amplitude Amplification

**Reference:** 3Blue1Brown - *But what is quantum computing? (Grover's Algorithm)*

## Key Takeaways
- Searching an unstructured space of $N = 2^4 = 16$ states takes $O(N)$ queries classically, but $O(\\sqrt{N})$ iterations with Grover's algorithm.
- Although the full state vector lives in 16 dimensions, every iteration stays inside the 2D plane spanned by the target state $|w\\rangle$ and the equal superposition of non-target states $|w_\\perp\\rangle$.
- **Oracle:** flips the sign of the target amplitude (reflection across $|w_\\perp\\rangle$). Probabilities do not change yet.
- **Diffuser:** reflects around the uniform state $|s\\rangle$ (inversion about the mean amplitude), rotating the state by $2\\theta$ toward $|w\\rangle$ each round.
- Optimal iteration count is $\\lfloor \\frac{\\pi}{4}\\sqrt{N} \\rfloor = 3$, peaking at **96.1%** for $N = 16$. Running a 4th iteration causes **over-rotation**, dropping success probability to **58.2%**.

## Animation (Oracle + Diffuser Reflections)
![Grover 2D geometric animation](../projects/02_grover_2d/grover_animation.gif)

## Static Analysis (2D Plane, Distribution & Over-Rotation)
![Grover 2D static analysis](../projects/02_grover_2d/grover_2d.png)
