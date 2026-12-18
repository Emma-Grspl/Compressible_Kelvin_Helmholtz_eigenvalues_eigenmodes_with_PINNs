# Ready-to-use LaTeX figure environments

These snippets are integration aids only. They are not applied automatically to the manuscript.

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/main/section_03_classical_reference_solutions/classical_spectral_landscapes_and_evaluation_supports.pdf}
  \caption{Classical spectral landscapes and sampled evaluation supports in the subsonic and supersonic regimes. Blank supersonic regions are unsampled and are not assigned a stability classification.}
  \label{fig:classical_spectral_landscapes_supports}
\end{figure*}
\fi
```

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/main/section_04_physics_informed_spectral_atlas/subsection_04_02_atlas_construction_and_routing/subsonic_and_supersonic_atlas_geometry.pdf}
  \caption{Frozen subsonic and supersonic atlas geometries, retained modal representations, routing, and training anchors.}
  \label{fig:atlas_geometry_comparison}
\end{figure*}
\fi
```

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/spectral_and_modal_accuracy_maps.pdf}
  \caption{Canonical spectral and modal accuracy on the two historical 2,000-coordinate evaluation sets.}
  \label{fig:atlas_accuracy_comparison}
\end{figure*}
\fi
```

```latex
% Partial compatibility: revise the caption before replacing the current block.
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/main/section_05_results/subsection_05_02_atlas_accuracy_robustness_and_continuity/complex_eigenmode_reconstruction.pdf}
  \caption{Representative complex eigenmode reconstructions using the validated historical subsonic and supersonic panels.}
  \label{fig:cf07_complex_eigenmode_reconstruction}
\end{figure*}
\fi
```

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=0.98\textwidth]{assets_article/main/section_05_results/subsection_05_03_independent_generalization_and_shooting/historical_and_independent_method_comparison.pdf}
  \caption{Historical and independent joint success for direct inference and four shooting initialization strategies.}
  \label{fig:historical_independent_method_comparison}
\end{figure*}
\fi
```

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/main/section_05_results/subsection_05_05_computational_efficiency_and_construction_costs/computational_performance_comparison.pdf}
  \caption{Recorded online durations and documented offline resource accounting. CPU and GPU allocations are reported separately.}
  \label{fig:computational_performance_comparison}
\end{figure*}
\fi
```

```latex
\ifKHfigures
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{assets_article/supplementary/section_s05_ablation_of_explicit_physical_losses/physics_informed_vs_data_only_ablation.pdf}
  \caption{Paired physical-loss ablation for selected experts: 468 subsonic and 725 supersonic predictions. Data-only models retain architectural physical priors.}
  \label{fig:supp_physics_loss_ablation}
\end{figure*}
\fi
```
