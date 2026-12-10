#include "../include/application.hpp"
#include "../include/comparison.hpp"
#include "../include/config.hpp"
#include "../include/mesh.hpp"
#include "../include/output.hpp"
#include "../include/simulation.hpp"
#include "../include/timing.hpp"
#include "../include/validation.hpp"
#ifdef LAB1_CUDA
#include "../include/cuda_solver.hpp"
#include <future>
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

void help() {
    std::cout << "Lab1 N=6. C++17.\n"
              << "  lab1 [--plot] [--out results] [--time 0..100] [--prefix lab1_N6]\n"
              << "       [--conductivity 50] [--robin cooling|literal]\n"
              << "       [--arc zero|convection|heat|insulated] [--strict-step | --substeps]\n"
              << "  lab1 --snapshot RESULTS.txt OUTDIR H TIME\n"
              << "  lab1 --compare RESULTS.txt ANSYS.txt\n"
              << "  lab1 --self-test\n"
              << "Defaults: circle (155,255), R=50; left/right T=100; hole insulated.\n"
              << "Top/bottom: dT/dn=-T; outer arc: T=0, matching reference type 4.\n"
              << "lambda=50, c=rho=1. --conductivity 1 selects the assignment coefficient.\n"
              << "Four calculations: h=5,10; output every 1 s through 100 s.\n"
              << "Implicit X/Y sweeps with the Thomas algorithm, dt=1 s. Explicit Euler uses automatic internal substeps.\n"
              << "--strict-step refuses subcycling if the requested 1 s step is too large.\n"
              << "Use --plot for static PNG snapshots (no animation).\n";
}

int runApplication(int argc, char** argv) try {
    const double programStart = wallTime();
    std::string first = argc > 1 ? argv[1] : "";
    if (first == "--help") {
        help();
        return 0;
    }
    if (first == "--self-test") {
        selfTest();
        return 0;
    }
    if (first == "--compare") {
        if (argc != 4) {
            throw std::runtime_error("--compare requires two files");
        }
        compare(argv[2], argv[3]);
        return 0;
    }
    if (first == "--snapshot") {
        if (argc != 6) {
            throw std::runtime_error("--snapshot requires FILE OUTDIR H TIME");
        }
        int h = std::stoi(argv[4]);
        int time = std::stoi(argv[5]);
        if ((h != 5 && h != 10) || time < 0 || time > 100) {
            throw std::runtime_error("Invalid snapshot h/time");
        }
        snapshot(argv[2], argv[3], h, time);
        return 0;
    }

    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        if (opt == "--strict-step") {
            c.substeps = false;
            continue;
        }
        if (opt == "--plot") {
            c.plot = true;
            continue;
        }
        if (opt == "--substeps") {
            c.substeps = true;
            continue;
        }
        if (i + 1 == argc) {
            throw std::runtime_error("Missing option value: " + opt);
        }
        std::string v = argv[++i];
        if (opt == "--conductivity") {
            size_t used = 0;
            c.conductivity = std::stod(v, &used);
            if (used != v.size() || !std::isfinite(c.conductivity) || c.conductivity <= 0) {
                throw std::runtime_error("--conductivity must be a finite positive number");
            }
        } else if (opt == "--robin") {
            c.robin = v;
        } else if (opt == "--arc") {
            c.arc = v;
        } else if (opt == "--out") {
            c.out = v;
        } else if (opt == "--time") {
            c.plotTime = std::stoi(v);
        } else if (opt == "--prefix") {
            c.prefix = v;
        } else {
            throw std::runtime_error("Unknown option " + opt);
        }
    }

    if (c.robin != "cooling" && c.robin != "literal") {
        throw std::runtime_error("Specify --robin cooling or literal");
    }
    if (c.arc != "zero" && c.arc != "convection" && c.arc != "heat" && c.arc != "insulated") {
        throw std::runtime_error("Specify --arc zero, convection, heat or insulated");
    }
    if (c.plotTime < 0 || c.plotTime > 100) {
        throw std::runtime_error("--time must be 0..100");
    }
    if (c.prefix.empty() ||
        c.prefix.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
            std::string::npos) {
        throw std::runtime_error("Prefix must contain ASCII letters, digits, _ or -");
    }
    if (c.robin == "literal") {
        std::cerr
            << "WARNING: literal +T Robin condition is not passive cooling; h=5,10 does not resolve its 1 mm boundary scale.\n";
    }

#ifdef LAB1_CUDA
    // Let CUDA initialize while the host writes settings and prepares the first mesh.
    auto cudaReady = std::async(std::launch::async, initializeCuda);
#endif
    std::filesystem::create_directories(c.out);
    outline(c.out);

    auto settings = output(std::filesystem::path(c.out) / "settings.txt");
    settings << "N=6\nhole=circle (155,255), R=50 mm\nouter fillet=(350,250), R=150 mm\n"
             << "lambda=" << c.conductivity << "; c=rho=1\ninitial interior T=0\n"
             << "heated left/right T=100\nhole insulated\n"
             << "robin=" << c.robin << "; dT/dn=" << c.sign() << "*T\n"
             << "arc=" << c.arc << "\noutput_dt=1 s\nimplicit_dt=1 s\n"
             << "implicit_solver=Thomas X/Y sweeps\nexplicit_dt=see statistics.csv\n"
             << "end=100 s\nsubsteps_allowed=" << c.substeps << '\n';

    auto stats = output(std::filesystem::path(c.out) / "statistics.csv");
    stats << "h,method,unknowns,boundary_nodes,nnz_A,substeps,internal_dt,conductivity,"
          << "negative_offdiagonals,L_inf,max_iterations,max_relative_residual,"
          << "interior_min_final,interior_max_final,seconds_including_IO\n";

    for (int h : {5, 10}) {
        Mesh m(h, c);
        m.writeMesh(c.out);
#ifdef LAB1_CUDA
        if (cudaReady.valid()) {
            cudaReady.get();
        }
#endif
        Vec e = run(m, "explicit", stats);
        Vec im = run(m, "implicit", stats);
        double ma = 0;
        double sq = 0;
        for (int i = 0; i < m.n; ++i) {
            double d = e[i] - im[i];
            ma = std::max(ma, std::abs(d));
            sq += d * d;
        }
        std::cout << "h=" << h << ": explicit vs implicit at 100 s: max=" << ma
                  << ", RMS=" << std::sqrt(sq / m.n) << " deg C\n";
    }

    if (c.plot) {
        auto old = std::filesystem::current_path();
        std::filesystem::current_path(c.out);
        for (int h : {5, 10}) {
            for (const std::string method : {"explicit", "implicit"}) {
                for (const std::string suffix : {".gp"}) {
                    std::string cmd = "gnuplot " + stem(c, h, method) + suffix;
                    if (std::system(cmd.c_str()) != 0) {
                        std::filesystem::current_path(old);
                        throw std::runtime_error("gnuplot failed; numerical results have been saved");
                    }
                }
            }
        }
        std::filesystem::current_path(old);
    }

    // Close output streams before stopping the whole-program timer.
    stats.close();
    settings.close();
    const double programSeconds = wallTime() - programStart;
#if defined(LAB1_CUDA)
    const char* mode = "cuda";
#elif defined(_OPENMP)
    const char* mode = "openmp";
#else
    const char* mode = "serial";
#endif
    std::cout << std::setprecision(9) << "TIMING mode=" << mode
              << " program_seconds=" << programSeconds
              << " solution_for_seconds=" << solutionForSeconds << '\n';
    auto timing = output(std::filesystem::path(c.out) / "timing.csv");
    timing << "mode,program_seconds,solution_for_seconds\n"
           << mode << ',' << programSeconds << ',' << solutionForSeconds << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << '\n';
    return 1;
}
