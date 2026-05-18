# Incompressible Fluid Simulation in 2D

This simulation models the behavior of incompressible fluids in a 2D space using the Navier-Stokes equations.

I used Apple's `METAL` framework for GPU acceleration.

## Navier-Stokes equation for incompressible fluids:
$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla) \mathbf{u} = -\frac{1}{\rho} \nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}
$$

where,
- $\mathbf{u}\in \R^2$: velocity field
- $p\in \R$: pressure field
- $\rho\in \R$: density of the fluid
- $\nu\in \R$: kinematic viscosity
- $\mathbf{f}\in \R^2$: external force field

### Simple derivation:

Consider the velocity field $\mathbf{u}(\mathbf{x}, t)$. The change in velocity over time can be expressed as:

$$
\frac{D\mathbf{u}}{Dt}=\frac{d}{dt}\mathbf{u}(\mathbf{x}, t)
=\frac{\partial \mathbf{u}}{\partial t} + \frac{\partial \mathbf{x}}{\partial t}\cdot\nabla \mathbf{u}
=\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot\nabla)\mathbf{u}
$$

The forces acting on the fluid can be decomposed into three components: pressure, viscosity, and external forces. 
Here,

- $\mathbf{F}_{\text{pressure}} = -\nabla p$
- $\mathbf{F}_{\text{viscosity}} = \rho\nu \nabla^2 \mathbf{u}$
- $\mathbf{F}_{\text{external}} = \rho\mathbf{f}$

Combining these forces, we can express the total force acting on the fluid as:

$$
\begin{aligned}
\rho\frac{D\mathbf{u}}{Dt} &= \mathbf{F}_{\text{pressure}} + \mathbf{F}_{\text{viscosity}} + \mathbf{F}_{\text{external}}\\
&= -\nabla p + \rho\nu \nabla^2 \mathbf{u} + \rho\mathbf{f}
\end{aligned}
$$

Dividing both sides by $\rho$, we arrive at the Navier-Stokes equation for incompressible fluids:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u}\cdot \nabla) \mathbf{u} = -\frac{1}{\rho} \nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}
$$