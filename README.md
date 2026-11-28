# paramplane
ParamPlane is a runtime that decouples frozen model parameters from execution. It shares and streams weights to independent PyTorch workers, managing placement, materialization and prefetching across GPU topologies.
