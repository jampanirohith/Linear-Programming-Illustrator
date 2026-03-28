import numpy as np
import matplotlib.pyplot as plt
from solver import LPSolver
from visualizer import LPVisualizer2D
from examples import ExampleProblems

# ============================================================
# ISSUE 1: Matrix multiplication with lists
# @ operator only works with numpy arrays, not Python lists
# 
# SOLUTION: Convert to numpy arrays in find_vertices_2d()
# ============================================================

def find_vertices_2d(A_ub, b_ub, x_bounds, y_bounds):
    """
    Find all vertices of feasible region in 2D
    
    A vertex occurs at:
    1. Intersection of two constraint lines
    2. Intersection with axes (x=0 or y=0)
    3. Intersection with bounds
    """
    
    # FIX 1: Convert to numpy arrays immediately
    A_ub = np.array(A_ub, dtype=float)
    b_ub = np.array(b_ub, dtype=float)
    
    vertices = []
    tolerance = 1e-10
    
    # ========== FIND VERTICES: Two constraint intersections ==========
    n = len(A_ub)  # Number of constraints
    
    # Try all pairs of constraints
    for i in range(n):
        for j in range(i+1, n):
            try:
                # Solve system: A[i]·x = b[i], A[j]·x = b[j]
                # This finds where two constraint lines intersect
                A_sys = np.array([A_ub[i], A_ub[j]], dtype=float)
                b_sys = np.array([b_ub[i], b_ub[j]], dtype=float)
                
                # Solve for intersection point
                x = np.linalg.solve(A_sys, b_sys)
                
                # Check if point is feasible (satisfies all constraints)
                # This is CRITICAL: intersection might not be in feasible region
                constraint_check = np.all(A_ub @ x <= b_ub + tolerance)
                bounds_check = (x_bounds[0] <= x[0] <= x_bounds[1] and 
                               y_bounds[0] <= x[1] <= y_bounds[1])
                non_neg_check = np.all(x >= -tolerance)
                
                if constraint_check and bounds_check and non_neg_check:
                    vertices.append(tuple(x))
                    
            except np.linalg.LinAlgError:
                # Singular matrix = parallel lines, skip
                pass
    
    # ========== FIND VERTICES: Constraint intersections with axes ==========
    
    # Intersection with x-axis (y=0)
    for i in range(n):
        a1, a2 = A_ub[i]
        b = b_ub[i]
        
        # a1*x + a2*0 <= b  →  x <= b/a1
        if abs(a2) < tolerance and abs(a1) > tolerance:
            # Constraint is purely about x
            x_val = b / a1
            y_val = 0.0
            
            # Check feasibility
            if (np.all(A_ub @ [x_val, y_val] <= b_ub + tolerance) and
                x_val >= -tolerance and y_val >= -tolerance):
                vertices.append((x_val, y_val))
    
    # Intersection with y-axis (x=0)
    for i in range(n):
        a1, a2 = A_ub[i]
        b = b_ub[i]
        
        # a1*0 + a2*y <= b  →  y <= b/a2
        if abs(a1) < tolerance and abs(a2) > tolerance:
            # Constraint is purely about y
            x_val = 0.0
            y_val = b / a2
            
            # Check feasibility
            if (np.all(A_ub @ [x_val, y_val] <= b_ub + tolerance) and
                x_val >= -tolerance and y_val >= -tolerance):
                vertices.append((x_val, y_val))
    
    # ========== FIND VERTICES: Axis intersections ==========
    
    # Origin is always a vertex (if feasible)
    if np.all(A_ub @ [0, 0] <= b_ub + tolerance):
        vertices.append((0.0, 0.0))
    
    # Intersections with x-axis
    for i in range(n):
        a1, a2 = A_ub[i]
        b = b_ub[i]
        
        if abs(a1) > tolerance and abs(a2) > tolerance:
            # Line intersects x-axis at y=0
            x_val = b / a1
            y_val = 0.0
            
            if (x_val >= -tolerance and y_val >= -tolerance and
                np.all(A_ub @ [x_val, y_val] <= b_ub + tolerance)):
                vertices.append((x_val, y_val))
    
    # Intersections with y-axis
    for i in range(n):
        a1, a2 = A_ub[i]
        b = b_ub[i]
        
        if abs(a1) > tolerance and abs(a2) > tolerance:
            # Line intersects y-axis at x=0
            x_val = 0.0
            y_val = b / a2
            
            if (x_val >= -tolerance and y_val >= -tolerance and
                np.all(A_ub @ [x_val, y_val] <= b_ub + tolerance)):
                vertices.append((x_val, y_val))
    
    # ========== REMOVE DUPLICATES ==========
    # Round to avoid floating point duplicates
    unique_vertices = []
    for v in vertices:
        rounded = (round(v[0], 6), round(v[1], 6))
        if rounded not in unique_vertices:
            unique_vertices.append(rounded)
    
    return unique_vertices


# ============================================================
# ISSUE 2: Objective function coefficient sign
# scipy.optimize.linprog MINIMIZES by default
# But we want to MAXIMIZE 3x + 2y
# 
# SOLUTION: Negate coefficients for maximization
# ============================================================

def solve_and_visualize_2d(problem):
    """
    Solve 2D LP problem and create visualization
    
    Key points:
    1. linprog minimizes, so negate for maximization
    2. Convert all lists to numpy arrays
    3. Vertices show where optimal solution will be
    4. Optimal solution is always at a vertex
    """
    
    print(f"\n{'='*60}")
    print(f"Problem: {problem['name']}")
    print(f"{'='*60}")
    print(problem['description'])
    
    # ========== ISSUE FIX 2: Negate for maximization ==========
    # The original problem was:
    #   Maximize 3x + 2y
    # But linprog minimizes, so we minimize -3x - 2y
    # Then negate the result back

    c_original = problem['c']

    # Get problem type
    problem_type = problem.get('problem_type', 'minimization')

    # For maximization: negate coefficients
    # For minimization: use coefficients as-is
    if problem_type == 'maximization':
        c_for_solver = -np.array(c_original)
        is_maximization = True
        print(f"[Problem Type: Maximization]")
    else:
        c_for_solver = np.array(c_original)
        is_maximization = False
        print(f"[Problem Type: Minimization]")

    # Solve
    solver = LPSolver(c_for_solver, problem['A_ub'], problem['b_ub'])  # ✓ Use c_for_solver
    solution = solver.get_solution()

    # Negate back only if it was maximization
    if is_maximization:
        optimal_value = -solution['objective_value']
    else:
        optimal_value = solution['objective_value'] 
    
    print(f"\nOptimal Solution: {solution['x']}")
    print(f"Optimal Value: {optimal_value:.2f}")
    print(f"Success: {solution['success']}")
    print(f"Message: {solution['message']}")
    
    # ========== FIND VERTICES ==========
    vertices = find_vertices_2d(
        problem['A_ub'],
        problem['b_ub'],
        x_bounds=(-0.5, 8),
        y_bounds=(-0.5, 8)
    )
    
    print(f"\nVertices of Feasible Region:")
    print(f"{'x1':<8} {'x2':<8} {'3x+2y':<10}")
    print("-" * 26)
    
    for v in sorted(vertices):
        # Calculate objective value at each vertex
        obj_value = np.dot(c_original, v)
        print(f"{v[0]:<8.2f} {v[1]:<8.2f} {obj_value:<10.2f}")
    
    # ========== VISUALIZE ==========
    visualizer = LPVisualizer2D(
        c_original,  # Use original coefficients for visualization
        problem['A_ub'],
        problem['b_ub']
    )
    
    # Visualize with solution and vertices
    fig, ax = visualizer.visualize(
        optimal_point=solution['x'],
        vertices=vertices
    )
    
    plt.show()
    
    return solution


def main():
    """Main application"""
    print("="*60)
    print("Linear Programming Visualizer")
    print("="*60)
    
    # Get available examples
    examples = {
        '1': ExampleProblems.example1_simple_2d(),
        '2': ExampleProblems.example2_diet_problem(),
        '3': ExampleProblems.example3_production(),
    }
    
    print("\nAvailable Examples:")
    for key, ex in examples.items():
        print(f"  {key}. {ex['name']}")
    
    # Get user choice
    choice = input("\nSelect example (1-3): ").strip()
    
    if choice in examples:
        problem = examples[choice]
        solve_and_visualize_2d(problem)
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()