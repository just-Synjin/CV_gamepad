"""Common base of the pipeline agents: a thread with a shared stop signal."""

import threading
import traceback

# How long an agent waits for a message before checking the stop signal again.
POLL_S = 0.1


class Agent(threading.Thread):
    """A thread that runs `loop()` until the shared `stop` event is set.

    All agents share one threading.Event. Setting it (from the window when
    the user quits, or from an agent that crashed) tells every loop to end.

    An exception inside a thread does not reach the main thread on its own:
    the thread would just die and the pipeline would hang waiting for its
    messages. So it is caught here, stored in `error`, and `stop` is set so
    everyone shuts down and the main thread can report it.
    """

    def __init__(self, name: str, stop: threading.Event) -> None:
        # daemon=True: if the main thread exits anyway, this thread does not
        # keep the process alive. Normal shutdown still goes through stop.
        super().__init__(name=name, daemon=True)
        self.stop_event = stop
        self.error: BaseException | None = None

    @property
    def running(self) -> bool:
        return not self.stop_event.is_set()

    def run(self) -> None:  # called by Thread.start() in the new thread
        try:
            self.loop()
        except BaseException as exc:
            self.error = exc
            print(f"[{self.name}] crashed:")
            traceback.print_exc()
            self.stop_event.set()

    def loop(self) -> None:
        """The agent's work. Open resources here (inside the thread that
        uses them) with `with`, and repeat `while self.running:`."""
        raise NotImplementedError
