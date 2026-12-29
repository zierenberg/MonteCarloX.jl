using MonteCarloX
using Random
using Test


function test_event_queue()
    event_1 = (1.0, 1)
    event_2 = (2.0, 2)
    event_3 = (3.0, 3)

    queue = EventQueue{Int}()
    push!(queue, event_1)
    push!(queue, event_3)
    push!(queue, event_2)

    @test length(queue) == 3
    @test first(queue) == event_1
    @test length(queue) == 3
    @test popfirst!(queue) == event_1
    @test popfirst!(queue) == event_2
    @test popfirst!(queue) == event_3
    @test isempty(queue)
    @test_throws ArgumentError popfirst!(queue)

    queue = EventQueue{Int}(nextfloat(1.0))
    @test time(queue) == nextfloat(1.0)
    push!(queue, event_3)
    push!(queue, event_2)
    @test_throws ArgumentError push!(queue, event_1)
    @test popfirst!(queue) == event_2
    @test popfirst!(queue) == event_3

    queue = EventQueue{Int}(0.5)
    push!(queue, (1.2, 7))
    sampler = KineticSampler(MersenneTwister(1))
    t, ev = draw!(sampler, queue)
    @test t == 1.2
    @test ev == 7
    @test time(queue) == 1.2
    @test time(sampler) == 1.2
end

# The heap orders on time regardless of insertion order, so the ordering has to be checked
# against a reference sort rather than against the order things went in.
function test_event_queue_heap_ordering()
    rng = MersenneTwister(4711)
    for n in (1, 2, 3, 17, 500)
        times = sort(rand(rng, n) .* 100)
        shuffled = shuffle(rng, collect(1:n))
        queue = EventQueue{Int}()
        for i in shuffled
            push!(queue, (times[i], i))
        end
        @test length(queue) == n
        popped = [popfirst!(queue) for _ in 1:n]
        @test popped == [(times[i], i) for i in 1:n]
        @test isempty(queue)
    end

    # interleaved push/pop, including pushes that land before the current front
    queue = EventQueue{Int}()
    push!(queue, (10.0, 10))
    push!(queue, (20.0, 20))
    @test first(queue) == (10.0, 10)
    push!(queue, (5.0, 5))
    @test first(queue) == (5.0, 5)
    @test popfirst!(queue) == (5.0, 5)
    push!(queue, (12.0, 12))                    # after the clock (5.0), before the old front
    @test popfirst!(queue) == (10.0, 10)
    @test popfirst!(queue) == (12.0, 12)
    @test popfirst!(queue) == (20.0, 20)

    # popfirst! owns the clock, so the past-guard tracks it with no separate bookkeeping
    queue = EventQueue{Int}()
    push!(queue, (3.0, 1))
    @test time(queue) == 0.0
    popfirst!(queue)
    @test time(queue) == 3.0
    @test_throws ArgumentError push!(queue, (2.9, 2))
end

@testset "Event Handler" begin
    @testset "EventQueue heap ordering" begin
        test_event_queue_heap_ordering()
    end
    @testset "EventQueue" begin
        test_event_queue()
    end
end
