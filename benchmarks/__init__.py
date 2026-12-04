"""Disposable measurement harnesses. Not part of the shipped package.

Nothing in `jarvis/` imports anything from here, and nothing here is wired into the
application. These are instruments: they build a throwaway world, run the real JARVIS
against it, and write down what happened.

**Not to be confused with `jarvis.benchmark`**, which is a different thing with an
unfortunately similar name. That one is *inside* the package and measures **models** --
eleven task families against synthetic data, producing the `ScoreBook` the router ranks
by. This one is *outside* the package and measures **JARVIS**: whether the whole agent,
with whatever model the router happens to pick, carries a real job to a verified finish.

One asks "which model is best at this kind of request". The other asks "does the thing
we built actually work".
"""
