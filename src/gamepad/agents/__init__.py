"""The four pipeline stages, each running in its own thread.

    perception -> recognition -> control -> output (60 Hz)
                                    |
                                    +-> snapshot for the debug window

See pipeline.py for how they are connected.
"""
