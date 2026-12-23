#!/usr/bin/env julia
# Frequency-domain perturbation theory for Fuzz_Comparison_Bench.cir.
# Only Julia standard libraries. For usage: julia Dallas_Perturbation.jl --help
#
# Convention: x(t) = x_DC + sum_k eps^k sum_n x[k,n] exp(i*n*w*t),
# x[k,-n] = conj(x[k,n]), eps = source peak amplitude / Aref.
# At each perturbation order, compute the nonlinear source from lower
# orders ONLY, Fourier project that finite trigonometric polynomial, and
# solve the same linearized nodal system at each generated harmonic.
#
# The "static" device model is an approximation to SPICE Gummel-Poon:
# forward/reverse transport, Early factor, high-injection base charge,
# base recombination and terminal series resistances. Junction charge,
# transit times, temperature scaling, and exact SPICE implementation
# details are omitted. "simple" is forward-active, fixed beta.
# Neither model should be trusted beyond its weakly nonlinear regime.

using LinearAlgebra
using Printf

Base.@kwdef struct Config
    model::Symbol = :static
    freq::Float64 = 440.0
    aref::Float64 = 1e-3
    fuzz::Float64 = 1.0
    vcc::Float64 = 9.0
    rs::Float64 = 1e3
    cin::Float64 = 2.2e-6
    r1::Float64 = 33e3
    r2::Float64 = 330.0
    r3::Float64 = 5.6e3
    rfb::Float64 = 100e3
    cf::Float64 = 22e-6
    cout::Float64 = 10e-9
    rl::Float64 = 1/(1/500e3+1/1e6)
    vt::Float64 = 8.617333262e-5*300.15
    IS::Float64 = 14.34e-15
    BF::Float64 = 255.9
    BR::Float64 = 6.092
    VAF::Float64 = 74.03
    IKF::Float64 = 0.2847
    ISE::Float64 = 14.34e-15
    NE::Float64 = 1.307
    RB::Float64 = 10.0
    RC::Float64 = 1.0
    RE::Float64 = 0.1
end

struct Network
    cfg::Config
    names::Vector{String}
    G::Matrix{Float64}
    C::Matrix{Float64}
    supply::Vector{Float64}
    drive::Vector{Float64}
    terminals::Vector{NTuple{3,Int}}  # (base, collector, emitter), 0 = ground
    guess::Vector{Float64}
end

function stamp!(M, a, b, value)
    a != 0 && (M[a,a] += value)
    b != 0 && (M[b,b] += value)
    if a != 0 && b != 0
        M[a,b] -= value
        M[b,a] -= value
    end
end

function network(c::Config)
    @assert c.model in (:simple,:static)
    @assert 0 <= c.fuzz <= 1 && c.freq>0 && c.aref>0
    names = ["f_in","f_b1","f_b2","f_e2","f_c2","f_tap","f_w","f_out"]
    terminals = [(2,3,0),(3,5,4)]
    if c.model == :static
        append!(names, ["q1_b","q1_c","q1_e","q2_b","q2_c","q2_e"])
        terminals = [(9,10,11),(12,13,14)]
    end
    N=length(names)
    G=zeros(N,N); C=zeros(N,N); supply=zeros(N); drive=zeros(N)
    stamp!(G,1,0,1/c.rs); drive[1]=1/c.rs  # source -> Norton equivalent
    stamp!(C,1,2,c.cin)
    stamp!(G,3,0,1/c.r1); supply[3]=c.vcc/c.r1
    stamp!(G,6,0,1/c.r2); supply[6]=c.vcc/c.r2
    stamp!(G,6,5,1/c.r3)
    stamp!(G,4,2,1/c.rfb)
    rt=1+998*(1-c.fuzz); rb=1+998*c.fuzz
    stamp!(G,4,7,1/rt); stamp!(G,7,0,1/rb); stamp!(C,7,0,c.cf)
    stamp!(C,6,8,c.cout); stamp!(G,8,0,1/c.rl)
    guess=[0.0,0.61,1.34,0.70,4.4,8.75,0.70*rb/(rt+rb),0.0]
    if c.model==:static
        stamp!(G,2,9,1/c.RB); stamp!(G,3,10,1/c.RC); stamp!(G,11,0,1/c.RE)
        stamp!(G,3,12,1/c.RB); stamp!(G,5,13,1/c.RC); stamp!(G,4,14,1/c.RE)
        append!(guess,[0.61,1.34,0.0,1.34,4.4,0.70])
    end
    Network(c,names,G,C,supply,drive,terminals,guess)
end

# Taylor jets: array entry k+1 is the coefficient of eps^k (not a derivative).
function jmul(a,b)
    N=length(a)-1; z=zeros(N+1)
    for k=0:N, l=0:k
        z[k+1]+=a[l+1]*b[k-l+1]
    end
    z
end
function jdiv(a,b)
    N=length(a)-1; z=zeros(N+1)
    for k=0:N
        r=a[k+1]
        for l=1:k
            r-=b[l+1]*z[k-l+1]
        end
        z[k+1]=r/b[1]
    end
    z
end
function jexp(a)
    N=length(a)-1; z=zeros(N+1); z[1]=exp(a[1])
    for k=1:N
        for l=1:k
            z[k+1]+=l*a[l+1]*z[k-l+1]
        end
        z[k+1]/=k
    end
    z
end
function jexpm1(a)
    z=jexp(a); z[1]=expm1(a[1]); z
end
function jsqrt(a)
    N=length(a)-1; z=zeros(N+1); z[1]=sqrt(a[1])
    for k=1:N
        r=a[k+1]
        for l=1:k-1
            r-=z[l+1]*z[k-l+1]
        end
        z[k+1]=r/(2*z[1])
    end
    z
end
function jconst(a,x)
    z=zeros(length(a)); z[1]=x; z
end

# All currents are defined positive into their respective device terminals.
function terminal_currents(c::Config, vbe, vbc)
    f=c.IS*jexpm1(vbe/c.vt)
    if c.model==:simple
        ib=f/c.BF; ic=f
        return ib,ic,-(ib+ic)
    end
    r=c.IS*jexpm1(vbc/c.vt)
    forwardbase=f/c.BF+c.ISE*jexpm1(vbe/(c.NE*c.vt))
    reversebase=r/c.BR
    # Forward Early effect, no reverse Early voltage. Base-charge factor
    # uses forward high-injection parameter IKF (reverse IK not supplied).
    early=jconst(vbc,1.0)-vbc/c.VAF
    qhigh=(jconst(f,1.0)+jsqrt(jconst(f,1.0)+4*f/c.IKF))/2
    transport=jdiv(jmul(f-r,early),qhigh)
    ib=forwardbase+reversebase
    ic=transport-reversebase
    ie=-transport-forwardbase
    return ib,ic,ie
end

function device_sources(net::Network, jets)
    # jets is Nnode x (order+1); returns two Nnode x (order+1) KCL terms.
    N,K=size(jets)
    out=[zeros(N,K),zeros(N,K)]
    for (q,(b,c,e)) in enumerate(net.terminals)
        vb=b==0 ? zeros(K) : jets[b,:]
        vc=c==0 ? zeros(K) : jets[c,:]
        ve=e==0 ? zeros(K) : jets[e,:]
        terms=terminal_currents(net.cfg,vb-ve,vb-vc)
        for (i,current) in zip((b,c,e),terms)
            i!=0 && (out[q][i,:] .+= current)
        end
    end
    out
end

function dc_residual(net,v)
    src=device_sources(net,reshape(v,:,1))
    net.G*v-net.supply+vec(src[1]+src[2])
end
function jacobian(net,v)
    N=length(v); J=copy(net.G)
    jets=hcat(v,zeros(N))
    for j=1:N
        jets[:,2].=0
        jets[j,2]=1
        src=device_sources(net,jets)
        J[:,j].+=src[1][:,2]+src[2][:,2]
    end
    J
end
function operating_point(net)
    v=copy(net.guess)
    for iter=1:100
        r=dc_residual(net,v)
        norm(r,Inf)<1e-12 && return v
        dv=-(jacobian(net,v)\r)
        rate=1.0
        while rate>1e-9
            trial=v+rate*dv
            rtrial=try
                dc_residual(net,trial)
            catch exc
                exc isa DomainError || rethrow()
                fill(Inf,length(v))
            end
            if all(isfinite,rtrial) && norm(rtrial,Inf)<norm(r,Inf)
                v=trial; break
            end
            rate/=2
        end
        rate>1e-9 || error("DC Newton line search stalled; check parameters")
    end
    error("DC operating point did not converge")
end

struct Solution
    net::Network
    dc::Vector{Float64}
    # x[k+1][:,n+1] is order k, positive harmonic n, including DC n=0.
    x::Vector{Matrix{ComplexF64}}
    q1::Vector{Matrix{ComplexF64}}  # response to Q1 order-k source alone
    q2::Vector{Matrix{ComplexF64}}  # response to Q2 order-k source alone
    maxresidual::Float64
end

function solve_perturbation(net::Network, order::Int)
    order>=1 || error("order must be at least one")
    dc=operating_point(net); N=length(dc); c=net.cfg
    x=[zeros(ComplexF64,N,k+1) for k=0:order]
    q1=deepcopy(x); q2=deepcopy(x); x[1][:,1]=dc
    J=jacobian(net,dc); omega=2pi*c.freq
    matrices=[complex.(J)+im*n*omega*net.C for n=0:order]
    factors=lu.(matrices)
    # SINE(0 A FREQ), not cosine: positive-frequency coefficient -i*A/2.
    rhs=-im*c.aref/2*net.drive
    x[2][:,2]=factors[2]\rhs
    errorbound=norm(matrices[2]*x[2][:,2]-rhs,Inf)
    # Exact quadrature for finite Fourier polynomials through requested order.
    # No time-integration or numerical differentiation of transistor currents.
    M=2*order+1
    angles=2pi*(0:M-1)/M
    for k=2:order
        F1=zeros(ComplexF64,N,k+1); F2=copy(F1)
        for theta in angles
            jets=zeros(N,k+1); jets[:,1]=dc
            # kth entry remains zero: its linear contribution is in J.
            for j=1:k-1
                jets[:,j+1]=real.(x[j+1][:,1])
                for n=1:j
                    jets[:,j+1].+=2*real.(x[j+1][:,n+1]*cis(n*theta))
                end
            end
            src=device_sources(net,jets)
            for n=mod(k,2):2:k
                phase=cis(-n*theta)/M
                F1[:,n+1].+=phase*src[1][:,k+1]
                F2[:,n+1].+=phase*src[2][:,k+1]
            end
        end
        for n=mod(k,2):2:k
            q1[k+1][:,n+1]=-(factors[n+1]\F1[:,n+1])
            q2[k+1][:,n+1]=-(factors[n+1]\F2[:,n+1])
            x[k+1][:,n+1]=q1[k+1][:,n+1]+q2[k+1][:,n+1]
            errorbound=max(errorbound,norm(matrices[n+1]*x[k+1][:,n+1]+F1[:,n+1]+F2[:,n+1],Inf))
        end
    end
    Solution(net,dc,x,q1,q2,errorbound)
end

function coefficient(sol,eps,n,cut=length(sol.x)-1)
    v=zeros(ComplexF64,length(sol.dc))
    for k=n:cut
        v.+=eps^k*sol.x[k+1][:,n+1]
    end
    v
end
function metrics(sol,amp,cut)
    eps=amp/sol.net.cfg.aref
    c=[coefficient(sol,eps,n,cut) for n=0:cut]
    A=[2*abs(v[8]) for v in c[2:end]]
    h2=length(A)>=2 ? A[2]/A[1] : 0.0
    h3=length(A)>=3 ? A[3]/A[1] : 0.0
    thd=norm(A[2:end])/A[1]
    eta=Float64[]
    for (b,_,e) in sol.net.terminals
        vbe=(b==0 ? 0im : sol.x[2][b,2])-(e==0 ? 0im : sol.x[2][e,2])
        push!(eta,2*eps*abs(vbe)/sol.net.cfg.vt)
    end
    # Individual order contributions, normalized to leading fundamental
    leading=abs(eps*sol.x[2][8,2])
    correction=cut>=3 ? abs(eps^3*sol.x[4][8,2])/leading : 0.0
    (amp=amp,gain=A[1]/amp,h2=h2,h3=h3,thd=thd,
     collector_dc_shift=real(c[1][5])-sol.dc[5],eta1=eta[1],eta2=eta[2],
     cubic_fundamental_correction=correction)
end

parseamp(s)=begin
    m=match(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)([mun]?)$"i,strip(s))
    m===nothing && error("invalid amplitude: $s")
    fr=Dict(""=>1.0,"m"=>1e-3,"u"=>1e-6,"n"=>1e-9)
    parse(Float64,m.captures[1])*fr[lowercase(m.captures[2])]
end

# Read the stepped .meas tables generated by the H2/H3 directives.
# Deliberately rejects missing/mismatched rows instead of guessing step alignment.
function read_meas_log(path,amps)
    tables=Dict("h2"=>Dict{Int,Float64}(),"h3"=>Dict{Int,Float64}())
    current=""
    for line in eachline(path)
        # Some Windows LTspice versions write UTF-16 logs; read those as text
        # converted to UTF-8 before using this parser.
        m=match(r"^\s*measurement:\s*(\w+)"i,line)
        if m!==nothing
            current=lowercase(m.captures[1])
            continue
        end
        haskey(tables,current) || continue
        m=match(r"^\s*(\d+)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s|$)",line)
        m===nothing && continue
        step=parse(Int,m.captures[1])
        1<=step<=length(amps) || error("log and --amps step counts disagree")
        tables[current][step]=parse(Float64,m.captures[2])
    end
    expected=Set(1:length(amps))
    all(Set(keys(tables[h]))==expected for h in ("h2","h3")) ||
        error("H2/H3 measurement tables missing or mismatched; check UTF-8 log and --amps")
    [(tables["h2"][i],tables["h3"][i]) for i in eachindex(amps)]
end

function write_results(sol,amps,prefix,observed)
    N=length(sol.x)-1
    rows=[metrics(sol,a,N) for a in amps]
    open(prefix*"_sweep.csv","w") do io
        println(io,"amp_V,output_gain,H2,H3,THD_percent,collector_DC_shift_V,eta1,eta2,cubic_fundamental_correction,H2_through_order3,H3_through_order3,SPICE_H2,SPICE_H3")
        for (i,r) in enumerate(rows)
            m3=metrics(sol,amps[i],min(N,3))
            obs=observed===nothing ? ("","") : observed[i]
            println(io,join((r.amp,r.gain,r.h2,r.h3,100*r.thd,r.collector_dc_shift,r.eta1,r.eta2,
                r.cubic_fundamental_correction,m3.h2,m3.h3,obs...),","))
        end
    end
    open(prefix*"_coefficients.csv","w") do io
        println(io,"order,harmonic,node,real_V,imag_V,Q1_source_response_real_V,Q1_source_response_imag_V,Q2_source_response_real_V,Q2_source_response_imag_V")
        for k=0:N, n=mod(k,2):2:k, (idx,name) in enumerate(sol.net.names)
            v=sol.x[k+1][idx,n+1]; a=sol.q1[k+1][idx,n+1]; b=sol.q2[k+1][idx,n+1]
            println(io,join((k,n,name,real(v),imag(v),real(a),imag(a),real(b),imag(b)),","))
        end
    end
    rows
end

function selfcheck()
    for model in (:simple,:static)
        sol=solve_perturbation(network(Config(model=model)),5)
        reference=model==:static ? (4.3743725163,6191.347) : (4.8749003653,9470.038)
        @assert isapprox(sol.dc[5],reference[1];rtol=1e-5)
        @assert isapprox(2*abs(sol.x[2][5,2])/sol.net.cfg.aref,reference[2];rtol=1e-4)
        @assert norm(dc_residual(sol.net,sol.dc),Inf)<1e-11
        @assert sol.maxresidual<1e-9
        r1=metrics(sol,1e-5,5); r2=metrics(sol,2e-5,5)
        @assert isapprox(log2(r2.h2/r1.h2),1;atol=0.01)
        @assert isapprox(log2(r2.h3/r1.h3),2;atol=0.02)
        println("Selfcheck passed for ",model)
    end
end

function main(args)
    if "--selfcheck" in args
        selfcheck()
        return
    end
    if "--help" in args
        println("""
        julia Dallas_Perturbation.jl [--model=static|simple] [--order=5]
          [--amps=10u,20u,50u,100u,200u,500u] [--freq=440]
          [--fuzz=1.0] [--rcff=5600] [--prefix=Dallas]
          [--log=/path/to/LTspice.log]
        --log expects UTF-8 stepped .meas H2/H3 tables, in --amps order.
        Writes <prefix>_sweep.csv and <prefix>_coefficients.csv.
        --selfcheck runs reference DC, gain and scaling checks.
        """)
        return
    end
    opts=Dict{String,String}()
    for arg in args
        st=split(arg,"=";limit=2)
        length(st)==2 && startswith(st[1],"--") || error("use --key=value; see --help")
        opts[st[1][3:end]]=st[2]
    end
    recognized=Set(["model","order","amps","freq","fuzz","rcff","prefix","log"])
    all(k in recognized for k in keys(opts)) || error("unknown argument; see --help")
    cfg=Config(model=Symbol(get(opts,"model","static")),freq=parse(Float64,get(opts,"freq","440")),
        fuzz=parse(Float64,get(opts,"fuzz","1.0")),r3=parse(Float64,get(opts,"rcff","5600")))
    N=parse(Int,get(opts,"order","5")); N>=3 || error("use order >= 3 for H2 and H3")
    amps=parseamp.(split(get(opts,"amps","10u,20u,50u,100u,200u,500u"),","))
    all(amps.>0) || error("amplitudes must be positive")
    sol=solve_perturbation(network(cfg),N)
    println("Model: ",cfg.model,"; order: ",N,"; reference amplitude: ",cfg.aref," V")
    println("DC operating point:")
    for (name,v) in zip(sol.net.names,sol.dc)
        @printf("  %-8s %12.6f V\n",name,v)
    end
    @printf("Collector small-signal gain: %.4g V/V\n",2*abs(sol.x[2][5,2])/cfg.aref)
    @printf("Output small-signal gain: %.4g V/V\n",2*abs(sol.x[2][8,2])/cfg.aref)
    @printf("Largest linear solve residual: %.3e A (order coefficients)\n",sol.maxresidual)
    @printf("DC KCL residual: %.3e A\n",norm(dc_residual(sol.net,sol.dc),Inf))
    observed=haskey(opts,"log") ? read_meas_log(opts["log"],amps) : nothing
    prefix=get(opts,"prefix","Dallas")
    rows=write_results(sol,amps,prefix,observed)
    println("\nInput (uV)        Gain           H2           H3     THD (%)  eta2    |fund. cubic/linear|")
    for r in rows
        @printf("%10.2f %12.4g %12.4g %12.4g %11.4g %6.3f %14.4g\n",1e6*r.amp,r.gain,r.h2,r.h3,100*r.thd,r.eta2,r.cubic_fundamental_correction)
    end
    # Ratios of successive amplitudes give finite-difference log-log slopes.
    println("\nFirst-two-point log-log slopes:")
    if length(rows)>=2 && amps[1]!=amps[2]
        @printf("  H2: %.5f, H3: %.5f\n",log(rows[2].h2/rows[1].h2)/log(amps[2]/amps[1]),log(rows[2].h3/rows[1].h3)/log(amps[2]/amps[1]))
    end
    println("\nSaved ",prefix,"_sweep.csv and ",prefix,"_coefficients.csv")
    println("Caution: eta >= 1 or a large cubic correction means the low-order expansion is suspect.")
end

if abspath(PROGRAM_FILE)==abspath(@__FILE__)
    main(ARGS)
end
