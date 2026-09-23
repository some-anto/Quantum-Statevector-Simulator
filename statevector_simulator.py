"""
Statevector Simulator - Core Selection Problem Statement 1

Build a statevector simulator for an n-qubit system using NumPy.

Your simulator must support:
    - Single qubit gates: X, H, Z
    - Two qubit gates: CNOT, CZ
    - Half entropy of the system: the von-Neumann entanglement entropy

You may ONLY use NumPy (and the Python standard library). No Qiskit,
no other quantum computing libraries.
"""

import numpy as np


class StatevectorSimulator:
    """A statevector simulator for an n-qubit quantum system."""

    def __init__(self, num_qubits: int):
        """
        Initialize the simulator in the |0...0> state.

        Args:
            num_qubits: Number of qubits n. The statevector must be a
                complex NumPy array of size 2**n.
        """
        self.num_qubits = num_qubits
        self.state = np.zeros(2**num_qubits, dtype=complex)  
        self.state[0] = 1   # initialize to |0...0>     Using Big-Endian

    def x(self, qubit: int) -> None:
        """Apply the Pauli-X (NOT) gate to the given qubit."""

        x_gate = np.array([[0, 1], [1, 0]])
        if qubit:
            U = np.eye(2, dtype=complex) 
        else:
            U = x_gate

        for i in range(1, self.num_qubits):
            if i == qubit:
                U = np.kron(U, x_gate)
            else:
                U = np.kron(U, np.eye(2, dtype=complex))

        self.state = U @ self.state

    def h(self, qubit: int) -> None:
        """Apply the Hadamard gate to the given qubit."""

        h_gate = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        if qubit:
            U = np.eye(2, dtype=complex) 
        else:
            U = h_gate
        
        for i in range(1, self.num_qubits):
            if i == qubit:
                U = np.kron(U, h_gate)
            else:
                U = np.kron(U, np.eye(2, dtype=complex))

        self.state = U @ self.state

    def z(self, qubit: int) -> None:
        """Apply the Pauli-Z gate to the given qubit."""

        z_gate = np.array([[1, 0], [0, -1]])
        if qubit:
            U = np.eye(2, dtype=complex) 
        else:
            U = z_gate
        
        for i in range(1, self.num_qubits):
            if i == qubit:
                U = np.kron(U, z_gate)
            else:
                U = np.kron(U, np.eye(2, dtype=complex))
        
        self.state = U @ self.state

    def cnot(self, control: int, target: int) -> None:
        """Apply a CNOT gate with the given control and target qubits."""

        x_gate = np.array([[0, 1], [1, 0]])
        p0 = np.array([[1, 0], [0,0]]) 
        p1 = np.array([[0, 0], [0,1]]) 

        if control != 0:
            m0 = np.eye(2, dtype=complex) 
        else:
            m0 = p0
        
        for i in range(1, self.num_qubits):
            if i == control:
                m0 = np.kron(m0, p0)
            else:
                m0 = np.kron(m0, np.eye(2, dtype=complex))

        if control == 0:
            m1 = p1
        elif target == 0:
            m1 = x_gate
        else:
            m1 = np.eye(2, dtype=complex)

        for i in range(1, self.num_qubits):
            if i == control:
                m1 = np.kron(m1, p1)
            elif i == target:
                m1 = np.kron(m1, x_gate)
            else:
                m1 = np.kron(m1, np.eye(2, dtype=complex))

        U = m0 + m1
        self.state = U @ self.state
        

    def cz(self, control: int, target: int) -> None:
        """Apply a controlled-Z gate with the given control and target qubits."""

        z_gate = np.array([[1, 0], [0, -1]])
        p0 = np.array([[1, 0], [0,0]]) 
        p1 = np.array([[0, 0], [0,1]]) 
        
        if control != 0:
            m0 = np.eye(2, dtype=complex) 
        else:
            m0 = p0
        
        for i in range(1, self.num_qubits):
            if i == control:
                m0 = np.kron(m0, p0)
            else:
                m0 = np.kron(m0, np.eye(2, dtype=complex))
        
        if control == 0:
            m1 = p1
        elif target == 0:
            m1 = z_gate
        else:
            m1 = np.eye(2, dtype=complex)
        
        for i in range(1, self.num_qubits):
            if i == control:
                m1 = np.kron(m1, p1)
            elif i == target:
                m1 = np.kron(m1, z_gate)
            else:
                m1 = np.kron(m1, np.eye(2, dtype=complex))
        
        U = m0 + m1
        self.state = U @ self.state

    def half_entropy(self) -> float:
        """
        Compute the entanglement entropy across the half bipartition.

        Returns:
            The half-cut entanglement entropy in bits.
        """
        k = np.int64(np.floor(self.num_qubits/2))
        state_matrix = self.state.reshape(2**k, 2**(self.num_qubits - k))

        rho = np.dot(state_matrix, state_matrix.conj().T)
        eigenvalues = np.linalg.eigh(rho)[0]

        sum = 0
        for value in eigenvalues:
            if value:
                sum -= value * np.log2(value)

        return sum


    def get_statevector(self) -> np.ndarray:
        """Return the current statevector as a NumPy array."""
        return self.state

    def get_probabilities(self) -> np.ndarray:
        """Return the current probabilities as a Numpy array"""
        return np.abs(self.state)**2

    def reset(self) -> None:
        """Reset the simulator back to the |0...0> state."""
        self.state = np.zeros(2**self.num_qubits, dtype=complex)  
        self.state[0] = 1   # initialize to |0...0>

    def grover_2qubit(self, marked_state: int) -> None:
        """
        Run Grover's search algorithm on 2 qubits using your simulator.

        The marked state should have probability ~1 after one iteration.

        Args:
            marked_state: Index (0 to 3) of the state the oracle marks.
        """

        # Equal Superposition
        self.h(0)
        self.h(1)

        # Oracle  
        if marked_state == 0:
            self.x(0)
            self.x(1)
            self.cz(0,1)
            self.x(0)
            self.x(1)
        elif marked_state == 1:
            self.x(0)
            self.cz(0,1)
            self.x(0)
        elif marked_state == 2:
            self.x(1)
            self.cz(0,1)
            self.x(1)
        else:
            self.cz(0,1)

        # Diffusion
        self.h(0)
        self.h(1)
        self.x(0)
        self.x(1)
        self.cz(0,1)
        self.x(0)
        self.x(1)
        self.h(0)
        self.h(1)

if __name__ == "__main__":
    # Run 2-qubit Grover search marking the state |11> (index 3).
    simulator = StatevectorSimulator(2)
    marked_state = 3
    simulator.grover_2qubit(marked_state)
    final_state = simulator.get_statevector()
    probabilities = simulator.get_probabilities()

    print("Final statevector:", final_state)
    print("Probabilities:", probabilities)
    print("Measured state:", np.argmax(probabilities))
