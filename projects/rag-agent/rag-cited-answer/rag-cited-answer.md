## What citation validation can guarantee

Retrieval determines which source ids were available for one answer. Citation validation compares the labels written in the answer with that retrieved set. This catches invented source ids and uncited answers before they are shown as grounded.

The check is structural rather than semantic. A valid id may still be attached to a sentence that the source does not support, so production systems often add a separate claim-to-evidence evaluation step.