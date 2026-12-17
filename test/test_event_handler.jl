using MonteCarloX
using Random
using Test

# `step!` both draws and advances; these tests want the draw alone, so start from a zeroed
# clock -- recovering dt as t - t0 would round once the clock has grown.
function draw!(sampler, source)
    set_time!(sampler, 0.0)
    return step!(sampler, source)
end


function test_event_queue()
    pass = true

    event_1 = (1.0, 1)
    event_2 = (2.0, 2)
    event_3 = (3.0, 3)

    queue = EventQueue{Int}()
    push!(queue, event_1)
    push!(queue, event_3)
    push!(queue, event_2)

    pass &= check(length(queue) == 3, "queue length == 3\n")
    pass &= check(first(queue) == event_1, "first(queue) peeks the earliest\n")
    pass &= check(length(queue) == 3, "first(queue) does not pop\n")
    pass &= check(popfirst!(queue) == event_1, "popfirst! returns event_1\n")
    pass &= check(popfirst!(queue) == event_2, "popfirst! returns event_2\n")
    pass &= check(popfirst!(queue) == event_3, "popfirst! returns event_3\n")
    pass &= check(isempty(queue), "queue empties\n")
    @test_throws ArgumentError popfirst!(queue)

    queue = EventQueue{Int}(nextfloat(1.0))
    pass &= check(time(queue) == nextfloat(1.0), "initial time set\n")
    push!(queue, event_3)
    push!(queue, event_2)
    @test_throws ArgumentError push!(queue, event_1)
    pass &= check(popfirst!(queue) == event_2, "popfirst! skips past events\n")
    pass &= check(popfirst!(queue) == event_3, "popfirst! returns event_3\n")

    queue = EventQueue{Int}(0.5)
    push!(queue, (1.2, 7))
    sampler = KineticSampler(MersenneTwister(1))
    t, ev = draw!(sampler, queue)
    pass &= check(t == 1.2, "a scheduled event lands at its own time, not an offset\n")
    pass &= check(ev == 7, "event from queue\n")
    pass &= check(time(queue) == 1.2, "queue time advanced\n")
    pass &= check(time(sampler) == 1.2, "sampler clock follows the queue\n")

    return pass
end

# The heap orders on time regardless of insertion order, so the ordering has to be checked
# against a reference sort rather than against the order things went in.
function test_event_queue_heap_ordering()
    rng = MersenneTwister(4711)
    pass = true

    for n in (1, 2, 3, 17, 500)
        times = sort(rand(rng, n) .* 100)
        shuffled = shuffle(rng, collect(1:n))
        queue = EventQueue{Int}()
        for i in shuffled
            push!(queue, (times[i], i))
        end
        pass &= length(queue) == n
        popped = [popfirst!(queue) for _ in 1:n]
        pass &= popped == [(times[i], i) for i in 1:n]
        pass &= isempty(queue)
    end
    pass = check(pass, "the heap pops in time order whatever the insertion order\n")

    # interleaved push/pop, including pushes that land before the current front
    queue = EventQueue{Int}()
    push!(queue, (10.0, 10))
    push!(queue, (20.0, 20))
    pass &= check(first(queue) == (10.0, 10), "front before the interleaved push\n")
    push!(queue, (5.0, 5))
    pass &= check(first(queue) == (5.0, 5), "a nearer event becomes the front\n")
    pass &= check(popfirst!(queue) == (5.0, 5), "the nearer event fires first\n")
    push!(queue, (12.0, 12))                    # after the clock (5.0), before the old front
    pass &= check(popfirst!(queue) == (10.0, 10), "ordering survives the interleave\n")
    pass &= check(popfirst!(queue) == (12.0, 12), "a later insert still sorts in\n")
    pass &= check(popfirst!(queue) == (20.0, 20), "the far event fires last\n")

    # popfirst! owns the clock, so the past-guard tracks it with no separate bookkeeping
    queue = EventQueue{Int}()
    push!(queue, (3.0, 1))
    pass &= check(time(queue) == 0.0, "the clock starts where it was set\n")
    popfirst!(queue)
    pass &= check(time(queue) == 3.0, "popfirst! advances the queue clock\n")
    @test_throws ArgumentError push!(queue, (2.9, 2))

    return pass
end

@testset "Event Handler" begin
    @testset "EventQueue heap ordering" begin
        @test test_event_queue_heap_ordering()
    end
    @testset "EventQueue" begin
        @test test_event_queue()
    end
end
