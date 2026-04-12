import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import PowerSystems from '../pages/PowerSystems.jsx'

describe('PowerSystems', () => {
  it('renders the page header text', () => {
    render(<PowerSystems />)
    expect(screen.getByText('SMIB Classical Model — 2nd Order')).toBeInTheDocument()
    expect(screen.getByText('Power Systems · Chapter 1')).toBeInTheDocument()
  })

  it('renders all five parameter slider labels', () => {
    render(<PowerSystems />)
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
    expect(screen.getByText('Xs')).toBeInTheDocument()
    expect(screen.getByText("E'")).toBeInTheDocument()
    expect(screen.getByText('Pm')).toBeInTheDocument()
  })

  it('renders all seven tab buttons', () => {
    render(<PowerSystems />)
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Power-Angle Curve/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows live modal badges in header with default params', () => {
    render(<PowerSystems />)
    expect(screen.getByText(/ωn\s*=/)).toBeInTheDocument()
    expect(screen.getByText(/ζ\s*=/)).toBeInTheDocument()
    // δ₀ appears in both the header badge and the SVG plot — use getAllByText
    expect(screen.getAllByText(/δ₀\s*=/).length).toBeGreaterThan(0)
  })

  it('switches to Pole Map tab and shows info panel', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Pole Map/i }))
    expect(screen.getByText('Electromechanical Mode')).toBeInTheDocument()
  })

  it('switches to Theory tab and shows equation table plus DAE section', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getByText('Model Equations')).toBeInTheDocument()
    expect(screen.getByText('Parameter Influence on Mode')).toBeInTheDocument()
    expect(screen.getByText(/DAE vs ODE Formulation/i)).toBeInTheDocument()
    expect(screen.getByText(/BDF1 at step/i)).toBeInTheDocument()
    expect(screen.getByText(/A-stability vs RK4/i)).toBeInTheDocument()
  })

  it('switches to Time Domain tab and shows fault clear control', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Fault clear time/i)).toBeInTheDocument()
  })

  it('switches to Phase Portrait tab and renders equilibrium labels', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    // SVG text labels for δ₀ and δu appear in the phase portrait
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/δu=/).length).toBeGreaterThan(0)
  })

  it('switches to Bifurcation tab and shows saddle-node annotation', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/saddle-node/i)).toBeInTheDocument()
    expect(screen.getByText(/Pmax=/i)).toBeInTheDocument()
  })

  it('switches to System tab and shows modal analysis section', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getByText('Modal Analysis')).toBeInTheDocument()
    expect(screen.getByText(/Controllability/i)).toBeInTheDocument()
  })

  // ── Phase 9: Navigation & Progression ──────────────────────────────

  it('shows all nine chapter nav buttons', () => {
    render(<PowerSystems />)
    expect(screen.getByRole('button', { name: /Ch\.0/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.1/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.2/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.3/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.4/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.5/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.6/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.7/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Ch\.8/i })).toBeInTheDocument()
  })

  it('shows visited progress counter starting at 1/9', () => {
    render(<PowerSystems />)
    expect(screen.getByText(/1\/9 chapters visited/i)).toBeInTheDocument()
  })

  it('shows Next button on Ch.1 (first chapter)', () => {
    render(<PowerSystems />)
    expect(screen.getByRole('button', { name: /Flux Decay →/i })).toBeInTheDocument()
  })

  it('shows Prev button to Mode Atlas on Ch.1 (ch0 precedes ch1)', () => {
    render(<PowerSystems />)
    // Ch.0 (Mode Atlas) precedes Ch.1, so a ← Mode Atlas prev button is shown
    expect(screen.getByRole('button', { name: /← Mode Atlas/i })).toBeInTheDocument()
  })

  it('navigates to Ch.2 via Next and shows correct content', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Flux Decay →/i }))
    // Ch2 header text
    expect(screen.getByText('Power Systems · Chapter 2')).toBeInTheDocument()
  })

  it('updates progress counter after visiting Ch.2', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Flux Decay →/i }))
    expect(screen.getByText(/2\/9 chapters visited/i)).toBeInTheDocument()
  })

  it('shows Prev button after navigating to Ch.2', async () => {
    const user = userEvent.setup()
    render(<PowerSystems />)
    await user.click(screen.getByRole('button', { name: /Flux Decay →/i }))
    expect(screen.getByRole('button', { name: /← SMIB 2nd/i })).toBeInTheDocument()
  })

  it('Ch.3 is locked until Ch.2 is visited', () => {
    render(<PowerSystems />)
    // Ch3 button should exist but be non-interactive (cursor: not-allowed implied by opacity)
    const ch3btn = screen.getByRole('button', { name: /Ch\.3/i })
    // The lock icon ⊘ appears before the label
    expect(ch3btn.textContent).toMatch(/⊘/)
  })

  it('Ch.4 is unlocked on initial render (prereq is ch1 which is pre-visited)', () => {
    render(<PowerSystems />)
    const ch4btn = screen.getByRole('button', { name: /Ch\.4/i })
    // Should NOT have lock icon since Ch.1 is already visited
    expect(ch4btn.textContent).not.toMatch(/⊘/)
  })
})
