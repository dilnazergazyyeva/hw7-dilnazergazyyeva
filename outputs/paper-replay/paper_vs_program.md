| Method | State / action, sweep / pass / update | Paper result | Program result | Difference | Status |
| --- | --- | ---: | ---: | ---: | --- |
| model_based | count(A;hit;B) | 2 | 2 | 0.00e+00 | match |
| model_based | count(A;hit;END) | 1 | 1 | 0.00e+00 | match |
| model_based | count(B;stick;END) | 2 | 2 | 0.00e+00 | match |
| model_based | count(C;hit;D) | 1 | 1 | 0.00e+00 | match |
| model_based | count(D;hit;E) | 1 | 1 | 0.00e+00 | match |
| model_based | count(E;stick;END) | 1 | 1 | 0.00e+00 | match |
| model_based | T(A;hit;B) | 2/3 | 0.6666666667 | 0.00e+00 | match |
| model_based | T(A;hit;END) | 1/3 | 0.3333333333 | 0.00e+00 | match |
| model_based | T(B;stick;END) | 1 | 1 | 0.00e+00 | match |
| model_based | T(C;hit;D) | 1 | 1 | 0.00e+00 | match |
| model_based | T(D;hit;E) | 1 | 1 | 0.00e+00 | match |
| model_based | T(E;stick;END) | 1 | 1 | 0.00e+00 | match |
| model_based | R(A;hit;B) | 0 | 0 | 0.00e+00 | match |
| model_based | R(A;hit;END) | -1 | -1 | 0.00e+00 | match |
| model_based | R(B;stick;END) | 0 | 0 | 0.00e+00 | match |
| model_based | R(C;hit;D) | 0 | 0 | 0.00e+00 | match |
| model_based | R(D;hit;E) | 0 | 0 | 0.00e+00 | match |
| model_based | R(E;stick;END) | 0 | 0 | 0.00e+00 | match |
| model_based | V1(A) | -1/3 | -0.3333333333 | 0.00e+00 | match |
| model_based | V1(B) | 0 | 0 | 0.00e+00 | match |
| model_based | V1(C) | 0 | 0 | 0.00e+00 | match |
| model_based | V1(D) | 0 | 0 | 0.00e+00 | match |
| model_based | V1(E) | 0 | 0 | 0.00e+00 | match |
| model_based | V2(A) | -1/3 | -0.3333333333 | 0.00e+00 | match |
| model_based | V2(B) | 0 | 0 | 0.00e+00 | match |
| model_based | V2(C) | 0 | 0 | 0.00e+00 | match |
| model_based | V2(D) | 0 | 0 | 0.00e+00 | match |
| model_based | V2(E) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | return(g1.s1 A) | 1 | 1 | 0.00e+00 | match |
| monte_carlo | return(g1.s2 B) | 1 | 1 | 0.00e+00 | match |
| monte_carlo | return(g2.s1 A) | -1 | -1 | 0.00e+00 | match |
| monte_carlo | return(g3.s1 C) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | return(g3.s2 D) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | return(g3.s3 E) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | return(g4.s1 A) | -1 | -1 | 0.00e+00 | match |
| monte_carlo | return(g4.s2 B) | -1 | -1 | 0.00e+00 | match |
| monte_carlo | count(A) | 3 | 3 | 0.00e+00 | match |
| monte_carlo | count(B) | 2 | 2 | 0.00e+00 | match |
| monte_carlo | count(C) | 1 | 1 | 0.00e+00 | match |
| monte_carlo | count(D) | 1 | 1 | 0.00e+00 | match |
| monte_carlo | count(E) | 1 | 1 | 0.00e+00 | match |
| monte_carlo | avg(A) | -1/3 | -0.3333333333 | 0.00e+00 | match |
| monte_carlo | avg(B) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | avg(C) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | avg(D) | 0 | 0 | 0.00e+00 | match |
| monte_carlo | avg(E) | 0 | 0 | 0.00e+00 | match |
| td0 | pass1 g1.s1 new V(A) | 0 | 0 | 0.00e+00 | match |
| td0 | pass1 g1.s2 new V(B) | 0.1 | 0.1 | 0.00e+00 | match |
| td0 | pass1 g2.s1 new V(A) | -0.1 | -0.1 | 0.00e+00 | match |
| td0 | pass1 g3.s1 new V(C) | 0 | 0 | 0.00e+00 | match |
| td0 | pass1 g3.s2 new V(D) | 0 | 0 | 0.00e+00 | match |
| td0 | pass1 g3.s3 new V(E) | 0 | 0 | 0.00e+00 | match |
| td0 | pass1 g4.s1 new V(A) | -0.08 | -0.08 | 0.00e+00 | match |
| td0 | pass1 g4.s2 new V(B) | -0.01 | -0.01 | -8.67e-18 | match |
| td0 | pass2 g1.s1 new V(A) | -0.073 | -0.073 | -1.39e-17 | match |
| td0 | pass2 g1.s2 new V(B) | 0.091 | 0.091 | 0.00e+00 | match |
| td0 | pass2 g2.s1 new V(A) | -0.1657 | -0.1657 | -2.78e-17 | match |
| td0 | pass2 g3.s1 new V(C) | 0 | 0 | 0.00e+00 | match |
| td0 | pass2 g3.s2 new V(D) | 0 | 0 | 0.00e+00 | match |
| td0 | pass2 g3.s3 new V(E) | 0 | 0 | 0.00e+00 | match |
| td0 | pass2 g4.s1 new V(A) | -0.14003 | -0.14003 | -2.78e-17 | match |
| td0 | pass2 g4.s2 new V(B) | -0.0181 | -0.0181 | -3.47e-18 | match |
| td0 | final V(A) | -0.14003 | -0.14003 | -2.78e-17 | match |
| td0 | final V(B) | -0.0181 | -0.0181 | -3.47e-18 | match |
| td0 | final V(C) | 0 | 0 | 0.00e+00 | match |
| td0 | final V(D) | 0 | 0 | 0.00e+00 | match |
| td0 | final V(E) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass1 g1.s1 new Q(A;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass1 g1.s2 new Q(B;stick) | 0.1 | 0.1 | 0.00e+00 | match |
| q_learning | pass1 g2.s1 new Q(A;hit) | -0.1 | -0.1 | 0.00e+00 | match |
| q_learning | pass1 g3.s1 new Q(C;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass1 g3.s2 new Q(D;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass1 g3.s3 new Q(E;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass1 g4.s1 new Q(A;hit) | -0.08 | -0.08 | 0.00e+00 | match |
| q_learning | pass1 g4.s2 new Q(B;stick) | -0.01 | -0.01 | -8.67e-18 | match |
| q_learning | pass2 g1.s1 new Q(A;hit) | -0.072 | -0.072 | -1.39e-17 | match |
| q_learning | pass2 g1.s2 new Q(B;stick) | 0.091 | 0.091 | 0.00e+00 | match |
| q_learning | pass2 g2.s1 new Q(A;hit) | -0.1648 | -0.1648 | 0.00e+00 | match |
| q_learning | pass2 g3.s1 new Q(C;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass2 g3.s2 new Q(D;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass2 g3.s3 new Q(E;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | pass2 g4.s1 new Q(A;hit) | -0.13922 | -0.13922 | 0.00e+00 | match |
| q_learning | pass2 g4.s2 new Q(B;stick) | -0.0181 | -0.0181 | -3.47e-18 | match |
| q_learning | final Q(A;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(A;hit) | -0.13922 | -0.13922 | 0.00e+00 | match |
| q_learning | final Q(B;stick) | -0.0181 | -0.0181 | -3.47e-18 | match |
| q_learning | final Q(B;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(C;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(C;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(D;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(D;hit) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(E;stick) | 0 | 0 | 0.00e+00 | match |
| q_learning | final Q(E;hit) | 0 | 0 | 0.00e+00 | match |
