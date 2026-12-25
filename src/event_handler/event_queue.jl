"""
    EventQueue{T}([start_time])

Time-ordered queue of `(time, event)` pairs: the source for dynamics whose events are
**scheduled** rather than drawn from a rate — spike propagation along axonal delays, renewal
processes, self-exciting cascades. [`step!`](@ref) pops the earliest event and moves the clock
to it.

The queue is held as a binary min-heap on time, so both [`push!`](@ref) and
[`popfirst!`](@ref) cost `O(log N)` — which is what makes a long backlog of pending events
affordable. Events scheduled at exactly equal times pop in unspecified order.

The model owns the queue and writes into it, typically from the same `modify!` that applies the
event that caused the new one:

```julia
mutable struct Network
    queue::EventQueue{Int}
    ⋮
end

function MonteCarloX.modify!(net::Network, spiking::Int, t)
    for j in postsynaptic(net, spiking)
        net.v[j] += weight(net, spiking, j)
        net.v[j] > net.θ && push!(net.queue, (t + delay(net, spiking, j), j))
    end
end

advance!(KineticSampler(rng, net -> net.queue), net, T; modify! = modify!)
```

# API implemented
- `length`, `isempty`, `first` (peek the earliest, without popping)
- `push!(queue, (time, event))`, `popfirst!(queue)`
- `time(queue)`, `set_time!(queue, time)`
"""
mutable struct EventQueue{T} <: AbstractEventHandlerTime{T}
    heap::Vector{Tuple{Float64,T}}   # binary min-heap, ordered on time
    time::Float64                    # time of the event that fired last
end

EventQueue{T}(start_time::Number = 0.0) where T =
    EventQueue{T}(Tuple{Float64,T}[], Float64(start_time))

"""
    time(queue::EventQueue) -> Float64

The queue's current simulation time: the time at which the last event fired. Set by
[`popfirst!`](@ref), so the clock needs no separate bookkeeping.
"""
Base.time(queue::EventQueue) = queue.time

"""
    set_time!(queue, time)

Move the queue's clock to `time`. Scheduling an event before the clock is an error, so this is
how a restored or externally driven run states where in time it resumes.
"""
set_time!(queue::EventQueue, time::Number) = (queue.time = Float64(time); queue)

Base.length(queue::EventQueue) = length(queue.heap)
Base.isempty(queue::EventQueue) = isempty(queue.heap)

"""
    first(queue::EventQueue) -> (time, event)

The earliest pending `(time, event)`, without popping it: the peek a loop needs when it races the
queue against another source such as a background rate. The queue must be non-empty.
"""
Base.first(queue::EventQueue) = first(queue.heap)

"""
    push!(queue, (time, event))

Schedule `event` at absolute `time`, in `O(log N)`. Throws if `time` lies before the queue's own
clock — an event in the past is a modelling error, not something to drop silently.
"""
function Base.push!(queue::EventQueue{T}, timed_event::Tuple{Number,T}) where T
    t = Float64(first(timed_event))
    t < queue.time && throw(ArgumentError(
        "cannot schedule an event at t = $t: the queue's clock already stands at " *
        "$(queue.time), and an event in the past is a modelling error"))
    push!(queue.heap, (t, last(timed_event)))
    _sift_up!(queue.heap, length(queue.heap))
    return queue
end

"""
    popfirst!(queue) -> (time, event)

Remove and return the earliest pending event, in `O(log N)`, advancing the queue's own clock to
its time.
"""
function Base.popfirst!(queue::EventQueue)
    isempty(queue.heap) && throw(ArgumentError("no event to pop: the queue is empty"))
    earliest = @inbounds queue.heap[1]
    refilled = pop!(queue.heap)
    if !isempty(queue.heap)
        @inbounds queue.heap[1] = refilled
        _sift_down!(queue.heap, 1)
    end
    queue.time = first(earliest)
    return earliest
end

# Binary-heap sift operations. Both carry the moving item through the walk and write it once at
# its resting place, rather than swapping at every level.
function _sift_up!(heap::Vector, i::Int)
    item = @inbounds heap[i]
    while i > 1
        parent = i >> 1
        if first(@inbounds heap[parent]) <= first(item)
            break
        end
        @inbounds heap[i] = heap[parent]
        i = parent
    end
    @inbounds heap[i] = item
    return nothing
end

function _sift_down!(heap::Vector, i::Int)
    n = length(heap)
    item = @inbounds heap[i]
    while true
        child = 2i
        child > n && break
        if child < n && first(@inbounds heap[child + 1]) < first(@inbounds heap[child])
            child += 1
        end
        if first(@inbounds heap[child]) >= first(item)
            break
        end
        @inbounds heap[i] = heap[child]
        i = child
    end
    @inbounds heap[i] = item
    return nothing
end
