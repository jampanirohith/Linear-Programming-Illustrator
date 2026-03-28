import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection

class LPVisualizer2D:
    """Visualize 2D linear programming problems"""
    
    def __init__(self, c, A_ub, b_ub, x_bounds=(-1, 10), y_bounds=(-1, 10)):
        self.c = np.array(c)
        self.A_ub = np.array(A_ub)
        self.b_ub = np.array(b_ub)
        self.x_bounds = x_bounds
        self.y_bounds = y_bounds
        
    def plot_constraints(self, ax):
        """Plot constraint lines"""
        x = np.linspace(self.x_bounds[0], self.x_bounds[1], 300)
        
        for i in range(len(self.A_ub)):
            a1, a2 = self.A_ub[i]
            b = self.b_ub[i]
            
            if abs(a2) > 1e-10:
                y = (b - a1*x) / a2
                ax.plot(x, y, 'b-', linewidth=2, label=f'Constraint {i+1}')
                # Shade feasible region
                ax.fill_between(x, y, self.y_bounds[1], alpha=0.1, color='blue')
            else:
                ax.axvline(b/a1, color='b', linewidth=2)
        
        # Add non-negativity constraints
        ax.axhline(0, color='black', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=0.5)
        
        ax.set_xlim(self.x_bounds)
        ax.set_ylim(self.y_bounds)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x₁', fontsize=12)
        ax.set_ylabel('x₂', fontsize=12)
    
    def plot_objective_function(self, ax):
        """Plot objective function level curves"""
        x = np.linspace(self.x_bounds[0], self.x_bounds[1], 100)
        
        for z in np.linspace(0, 20, 10):
            if abs(self.c[1]) > 1e-10:
                y = (z - self.c[0]*x) / self.c[1]
                ax.plot(x, y, 'r--', alpha=0.3, linewidth=0.5)
        
        # Arrow showing direction of increase
        ax.arrow(1, 1, self.c[0]*0.5, self.c[1]*0.5, 
                head_width=0.3, head_length=0.2, fc='red', ec='red')
        ax.text(1.5, 1.5, 'Minimize', color='red', fontsize=10)
    
    def plot_vertices_and_optimal(self, ax, vertices, optimal_point):
        """Plot feasible region vertices and optimal solution"""
        # Plot vertices
        vertices = np.array(vertices)
        ax.plot(vertices[:, 0], vertices[:, 1], 'go', markersize=8, label='Vertices')
        
        # Plot optimal point
        ax.plot(optimal_point[0], optimal_point[1], 'r*', markersize=20, 
               label='Optimal Solution', zorder=5)
        
        # Highlight feasible region
        if len(vertices) > 2:
            hull = vertices
            polygon = Polygon(hull, alpha=0.2, facecolor='green', edgecolor='green')
            ax.add_patch(polygon)
    
    def visualize(self, optimal_point=None, vertices=None):
        """Create complete visualization"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        self.plot_constraints(ax)
        self.plot_objective_function(ax)
        
        if vertices is not None and optimal_point is not None:
            self.plot_vertices_and_optimal(ax, vertices, optimal_point)
        
        ax.legend(loc='upper right')
        ax.set_title('Linear Programming Visualization', fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig, ax

class LPVisualizer3D:
    """Visualize 3D linear programming problems"""
    
    def __init__(self, c, A_ub, b_ub):
        self.c = np.array(c)
        self.A_ub = np.array(A_ub)
        self.b_ub = np.array(b_ub)
    
    def visualize(self, optimal_point=None, vertices=None):
        """Create 3D visualization"""
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot vertices
        if vertices is not None:
            vertices = np.array(vertices)
            ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
                      c='green', s=100, marker='o', label='Vertices')
        
        # Plot optimal point
        if optimal_point is not None:
            ax.scatter(*optimal_point, c='red', s=200, marker='*', 
                      label='Optimal Solution')
        
        ax.set_xlabel('x₁')
        ax.set_ylabel('x₂')
        ax.set_zlabel('x₃')
        ax.set_title('3D Linear Programming Visualization')
        ax.legend()
        
        return fig, ax