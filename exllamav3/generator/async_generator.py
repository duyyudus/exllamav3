from __future__ import annotations
from .generator import Generator
from .job import Job
from concurrent.futures import ThreadPoolExecutor
import asyncio
import os
import torch

# Sentinel pushed to an AsyncJob's queue on cancellation so a consumer parked in queue.get() wakes up and
# exits, rather than waiting forever for results that will no longer be produced
_CANCELLED_SENTINEL = object()

# Run synchronous Generator.iterate() and idle_work() on a single dedicated worker thread so multi-second
# prefill chunks and pipeline flushes do not freeze the caller's asyncio event loop (HTTP intake, SSE,
# disconnects). EXL3_ASYNC_OFFLOAD=0 restores inline execution on the event loop for A/B testing.
_ASYNC_OFFLOAD = os.environ.get("EXL3_ASYNC_OFFLOAD", "1") != "0"

class AsyncGenerator:
    """
    Async wrapper for dynamic generator. See definition of Generator.
    """
    def __init__(self, *args, **kwargs):
        self.generator = Generator(*args, **kwargs)
        self.jobs = {}
        self.error = None
        self.condition = asyncio.Condition()
        self._offload = _ASYNC_OFFLOAD
        self._executor = ThreadPoolExecutor(max_workers = 1, thread_name_prefix = "exl3_gen") if self._offload else None
        self._in_iterate = False
        self._closing = False
        self._close_task = None
        self._pending_enqueues = []
        self._pending_cancels = []
        self._pending_mutators = []
        self._pending_forced_jobs = set()
        self.iteration_task = asyncio.create_task(self._run_iteration())

    async def _run_on_worker(self, loop, fn):
        """Run `fn` on the dedicated generator worker thread, keeping `_in_iterate` True until the
        worker thread has actually returned — even if this coroutine is cancelled mid-flight.
        If the worker itself raises while shutdown is waiting, propagate that exception instead of
        CancelledError so _run_iteration() records self.error and calls disk_page_cache.abort()
        before Generator.close() runs."""
        self._in_iterate = True
        fut = loop.run_in_executor(self._executor, fn)
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            worker_exc = None
            while not fut.done():
                try:
                    await asyncio.shield(fut)
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    worker_exc = e
                    break
            if worker_exc is None and fut.done() and not fut.cancelled():
                worker_exc = fut.exception()
            if worker_exc is not None:
                raise worker_exc
            raise
        finally:
            self._in_iterate = False

    def _drain_pending(self):
        """Apply enqueues, cancellations, and job mutators queued while iterate() ran on the worker thread."""
        if self._pending_enqueues:
            enq = self._pending_enqueues
            self._pending_enqueues = []
            for mode, j in enq:
                if mode == "prepared":
                    self.generator.pending_jobs.append(j)
                    if self.generator.disk_page_cache is not None:
                        for seq in j.sequences:
                            hashes = seq.page_hashes if seq.max_cached_pages is None \
                                else seq.page_hashes[:seq.max_cached_pages]
                            self.generator.disk_page_cache.prefetch(hashes, self.generator.pagetable.access_serial)
                else:
                    self.generator.enqueue(j)
        if self._pending_cancels:
            cancels = self._pending_cancels
            self._pending_cancels = []
            if self.error is None:
                for j in cancels:
                    self.generator.cancel(j)
        if self._pending_mutators:
            muts = self._pending_mutators
            self._pending_mutators = []
            self._pending_forced_jobs.clear()
            for async_job, fn in muts:
                if async_job.job not in self.jobs:
                    continue
                try:
                    fn()
                except Exception as e:
                    # Isolate any deferred mutator error to its owning job rather than latching
                    # the entire AsyncGenerator and killing unrelated concurrent requests.
                    if self.error is None:
                        try:
                            self.generator.cancel(async_job.job)
                        except Exception:
                            pass
                    self.jobs.pop(async_job.job, None)
                    async_job.put_result(e)

    def _run_mutator(self, async_job: AsyncJob, fn):
        if getattr(self, "_closing", False):
            raise RuntimeError("AsyncGenerator is closing or closed")
        if getattr(self, "_in_iterate", False):
            self._pending_mutators.append((async_job, fn))
        else:
            fn()

    async def _run_iteration(self):
        loop = asyncio.get_running_loop()
        try:
            while True:
                if getattr(self, "_closing", False):
                    return
                # Sleep while there is no async work registered. The condition releases its lock while waiting and
                # is notified by enqueue() or close(), so this background task does not spin between requests.
                async with self.condition:
                    # Wake when the first job arrives or when close() has cancelled the iteration task.
                    # While idle, continue the disk flush in steps (Generator.idle_work). Each step is short, so a
                    # new job waits for at most one step
                    while not (len(self.jobs) > 0 or self.iteration_task.cancelled() or getattr(self, "_closing", False)):
                        self._drain_pending()
                        if self.generator.has_idle_work():
                            try:
                                await asyncio.wait_for(self.condition.wait(), timeout = 0.25)
                            except asyncio.TimeoutError:
                                pass
                            if not self.jobs and not getattr(self, "_closing", False):
                                if self._executor is not None:
                                    await self._run_on_worker(loop, self.generator.idle_work)
                                    self._drain_pending()
                                else:
                                    self.generator.idle_work()
                        else:
                            await self.condition.wait()

                if getattr(self, "_closing", False):
                    return
                self._drain_pending()
                if not self.jobs:
                    continue

                # Drive exactly one synchronous generator step and fan out any returned events to the owning
                # AsyncJob queues. Missing jobs can happen if a job was cancelled after iterate() started.
                # Delivery must never block: this single task serves every job, so waiting on one stalled
                # consumer (e.g. a disconnected client that stopped draining its queue) would wedge the whole
                # generator (issue #227).
                if self._executor is not None:
                    results = await self._run_on_worker(loop, self.generator.iterate)
                    self.deliver_results(results)
                    self._drain_pending()
                else:
                    results = self.generator.iterate()
                    self.deliver_results(results)

                # Yield back to the event loop so result consumers and cancellation requests can run between
                # generator iterations, even if the synchronous generator immediately has more work available.
                await asyncio.sleep(0)

        except asyncio.CancelledError:
            # Silently return on cancel
            return

        except Exception as e:
            # If the generator throws an exception it won't pertain to any one ongoing job, so push it to all of
            # them. The iteration task ends here and the generator is unusable, so record the error and deliver
            # it to any job enqueued later as well, instead of letting those jobs wait forever on a dead loop.
            self.error = e
            # The cache contents are not known to be correct now: the disk tier must not keep them
            disk = getattr(self.generator, "disk_page_cache", None)
            if disk is not None:
                disk.abort()
            for async_job in self.jobs.values():
                async_job.put_result(e)
            self.jobs.clear()

    def deliver_results(self, results):
        """
        Fan generator results out to the owning AsyncJob queues. Missing jobs can happen if a job
        was cancelled after iterate() started. Delivery must never block: this single task serves
        every job, so waiting on one stalled consumer would wedge the whole generator (issue #227).
        """
        for result in results:
            job = result["job"]
            async_job = self.jobs.get(job)
            if not async_job:
                continue
            if result.get("stage") == "error":
                # Per-job failure contained by Generator.reap_failed_job. The raw exception
                # must go into the queue as an exception object, not as a result dict:
                # __aiter__ re-raises queued exceptions, which the server surfaces as an
                # error for this request. A dict here would instead stream as a clean
                # (empty) completion.
                async_job.put_result(result["error"])
                del self.jobs[job]
                continue
            async_job.put_result(result)
            if result["eos"]:
                del self.jobs[job]

    def enqueue(self, job: AsyncJob):
        if getattr(self, "_closing", False):
            raise RuntimeError("AsyncGenerator is closing or closed")

        # The iteration task died on a generator exception; surface it to the new job's consumer immediately
        if self.error is not None:
            job.put_result(self.error)
            return

        # Track the AsyncJob before enqueueing the underlying Job so any immediate generator result has a queue to
        # land in. The sync generator still owns scheduling and serial assignment.
        assert job.job not in self.jobs
        self.jobs[job.job] = job
        try:
            if self._in_iterate:
                if hasattr(job.job, "prepare_for_queue") and hasattr(self.generator, "job_serial"):
                    # Validate & assign serial synchronously (only touches immutable generator config and
                    # event-loop-owned job_serial), then append to pending_jobs once iterate() returns.
                    job.job.prepare_for_queue(self.generator, self.generator.job_serial)
                    self.generator.job_serial += 1
                    self._pending_enqueues.append(("prepared", job.job))
                else:
                    self._pending_enqueues.append(("raw", job.job))
            else:
                self.generator.enqueue(job.job)
        except Exception:
            # A rejected job (e.g. too long for the cache) must not stay tracked: it would never produce a
            # result, and a non-empty job map keeps the iteration loop spinning instead of idling
            del self.jobs[job.job]
            raise

        # Condition.notify_all() must run while holding the condition lock, so schedule a tiny coroutine instead of
        # trying to notify directly from this synchronous method.
        asyncio.create_task(self._notify_condition())

    async def _notify_condition(self):
        async with self.condition:
            self.condition.notify_all()

    async def close(self):
        if getattr(self, "_close_task", None) is None:
            self._closing = True
            self.iteration_task.cancel()
            self._close_task = asyncio.create_task(self._do_close())
        await asyncio.shield(self._close_task)

    async def _do_close(self):
        # Force a re-check of the condition to unlock the loop
        await self._notify_condition()
        try:
            await self.iteration_task
        except asyncio.CancelledError:
            pass

        # Wake any consumers still parked on job queues; no more results will be produced
        for async_job in self.jobs.values():
            async_job.put_result(_CANCELLED_SENTINEL)
        self.jobs.clear()
        self._pending_enqueues.clear()
        self._pending_cancels.clear()
        self._pending_mutators.clear()
        self._pending_forced_jobs.clear()

        # Release what the sync generator holds on the host (recurrent checkpoints, the CPU page cache
        # tier, pinned buffers) now: the failed jobs and their tracebacks can keep it reachable for a while.
        # On the offloaded path, running close() on the single-worker executor orders it strictly after any
        # in-flight iterate() / idle_work() that was still unwinding when iteration_task was cancelled.
        if self._executor is not None:
            loop = asyncio.get_running_loop()
            try:
                await loop.run_in_executor(self._executor, self.generator.close)
            finally:
                self._executor.shutdown(wait = True)
                self._executor = None
        else:
            self.generator.close()

    async def cancel(self, job: AsyncJob):
        # Remove the underlying Job from the synchronous generator first so no new tokens are produced, then drop
        # the async mapping so any late results from an in-flight iteration are ignored. Finally wake the job's
        # consumer in case it is parked in queue.get(), waiting for a result that will never arrive.
        # After a generator exception the sync generator's state is suspect and every job was already delivered
        # the error; don't poke it from consumers' cleanup handlers, or their except/finally blocks can be hit
        # with a second exception. During close() teardown, suppress synchronous cancellation so it cannot race
        # with Generator.close() running on the worker thread.
        if self.error is None and not getattr(self, "_closing", False):
            if self._in_iterate:
                # If the job has not entered pending_jobs yet, simply drop it from the pending enqueue list.
                before = len(self._pending_enqueues)
                self._pending_enqueues = [(m, j) for m, j in self._pending_enqueues if j is not job.job]
                if len(self._pending_enqueues) == before:
                    self._pending_cancels.append(job.job)
            else:
                self.generator.cancel(job.job)
        if job.job not in self.jobs:
            return
        del self.jobs[job.job]
        job.put_result(_CANCELLED_SENTINEL)


class AsyncJob:
    """
    Async wrapper for dynamic generator job. See definition of Job.
    """
    def __init__(self, generator: AsyncGenerator, *args: object, **kwargs: object):
        self.generator = generator
        self.job = Job(*args, **kwargs)
        # The queue is unbounded and written with put_nowait: the shared iteration task must never block on a
        # consumer that stopped draining (see _run_iteration). Growth is paced by the sync generator's own token
        # rate and ends when the job completes or is cancelled, which is the frontend's responsibility on client
        # disconnect.
        self.queue = asyncio.Queue()
        self.generator.enqueue(self)
        self.cancelled = False

    def put_result(self, result):
        self.queue.put_nowait(result)

    async def __aiter__(self):
        while True:
            # cancel() sets this flag after removing the job from the generator; the iterator exits cleanly instead
            # of waiting forever for an EOS event that will no longer be produced.
            if self.cancelled:
                break

            # Results are pushed by AsyncGenerator._run_iteration(). Exceptions are broadcast to all queues if the
            # shared generator loop fails, so consuming code sees the error at the await point. The sentinel wakes
            # this iterator when the job is cancelled from another task while parked here.
            result = await self.queue.get()
            if result is _CANCELLED_SENTINEL:
                break
            if isinstance(result, Exception):
                raise result
            yield result
            if result["eos"]:
                break

    def constrain_output_now(self, output: str | torch.Tensor):
        """
        Inject a fixed token string into the job's output stream; see Job.constrain_output_now. Safe to
        call from any coroutine on the generator's event loop. Note that tokens already sampled by the
        shared iteration task but still queued for this consumer precede the injection in the stream.
        """
        if getattr(self.generator, "_closing", False):
            raise RuntimeError("AsyncGenerator is closing or closed")
        if getattr(self.generator, "_in_iterate", False):
            # Validate and encode synchronously so caller exceptions match Job.constrain_output_now()
            assert self.job.generator is not None, \
                "Job must be enqueued before constraining output"
            if isinstance(output, torch.Tensor):
                assert output.dim() == 2 and output.shape[0] == 1, \
                    "Forced token IDs must be a (1, S) tensor"
                ids = output.to("cpu", torch.long)
            else:
                ids = self.job.generator.tokenizer.encode(
                    output,
                    encode_special_tokens = True,
                    add_bos = False,
                )
            assert ids.shape[-1] > 0, "Cannot constrain output to an empty token sequence"
            self.generator._pending_forced_jobs.add(self.job)
            self.generator._run_mutator(self, lambda: self.job.constrain_output_now(ids))
        else:
            self.job.constrain_output_now(output)

    def set_sampler(self, sampler):
        """
        Replace the sampler mid-generation; see Job.set_sampler. Safe to call from any coroutine on the
        generator's event loop, including the body of an `async for` over this job. Results already queued
        for this consumer were sampled before the change.
        """
        self.generator._run_mutator(self, lambda: self.job.set_sampler(sampler))

    def set_filters(self, filters):
        """
        Replace the filters mid-generation; see Job.set_filters and set_sampler above.
        """
        if getattr(self.generator, "_closing", False):
            raise RuntimeError("AsyncGenerator is closing or closed")
        if getattr(self.generator, "_in_iterate", False):
            # Preserve synchronous ValueError contract while a forced-output injection is draining
            if getattr(self.job, "forced_ids", None) is not None or \
                    self.job in self.generator._pending_forced_jobs:
                raise ValueError(
                    "Cannot replace filters while a constrain_output_now() injection is still pending"
                )
            self.generator._run_mutator(self, lambda: self.job.set_filters(filters))
        else:
            self.job.set_filters(filters)

    def set_banned_strings(self, banned_strings):
        """
        Replace the banned strings mid-generation; see Job.set_banned_strings and set_sampler above.
        """
        if getattr(self.generator, "_closing", False):
            raise RuntimeError("AsyncGenerator is closing or closed")
        if getattr(self.generator, "_in_iterate", False):
            # Preserve synchronous AssertionError check for recurrent rollback-window length limits
            if getattr(self.job, "generator", None) is not None and \
                    hasattr(self.job, "_check_banned_strings"):
                self.job._check_banned_strings([s.lower() for s in banned_strings or []])
            self.generator._run_mutator(self, lambda: self.job.set_banned_strings(banned_strings))
        else:
            self.job.set_banned_strings(banned_strings)

    async def cancel(self):
        # Delegate cancellation to the wrapper so it can update both the sync generator queue and the async job map,
        # then mark this iterator as closed for any current or future consumers.
        await self.generator.cancel(self)
        self.cancelled = True
