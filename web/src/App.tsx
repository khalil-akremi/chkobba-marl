import { MotionConfig } from "motion/react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import { AnalysisPage } from "./pages/AnalysisPage";
import { BenchmarkPage } from "./pages/BenchmarkPage";
import { ConfigurePage } from "./pages/ConfigurePage";
import { LiveGamePage } from "./pages/LiveGamePage";
import { ReplayPage } from "./pages/ReplayPage";

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <Routes>
          <Route element={<AppShell />}>
            <Route index element={<ConfigurePage />} />
            <Route path="games/:gameId" element={<LiveGamePage />} />
            <Route path="games" element={<LiveGamePage />} />
            <Route path="replay/:gameId?" element={<ReplayPage />} />
            <Route path="analysis/:gameId?" element={<AnalysisPage />} />
            <Route path="benchmarks" element={<BenchmarkPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </MotionConfig>
  );
}
