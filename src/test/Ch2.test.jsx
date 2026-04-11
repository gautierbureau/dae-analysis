import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch2 from '../pages/ps/Ch2.jsx'

describe('Ch2 — 3rd Order Flux-Decay Model', () => {
  it('renders the chapter header text', () => {
    render(<Ch2 />)
    expect(screen.getByText('Power Systems · Chapter 2')).toBeInTheDocument()
    expect(screen.getByText('SMIB Flux-Decay Model — 3rd Order')).toBeInTheDocument()
  })

  it('renders all seven parameter slider labels', () => {
    render(<Ch2 />)
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
    expect(screen.getByText('Xd')).toBeInTheDocument()
    expect(screen.getByText("X'd")).toBeInTheDocument()
    expect(screen.getByText("T'd0")).toBeInTheDocument()
    expect(screen.getByText('Efd')).toBeInTheDocument()
    expect(screen.getByText('Pm')).toBeInTheDocument()
  })

  it('renders all six tab buttons', () => {
    render(<Ch2 />)
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows live badges with default params', () => {
    render(<Ch2 />)
    // Default params produce a valid equilibrium — STABLE badge should appear
    expect(screen.getByText('STABLE')).toBeInTheDocument()
    expect(screen.getAllByText(/E'q\s*=/).length).toBeGreaterThan(0)
  })

  it('switches to Pole Map tab and shows Electromechanical Mode panel', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /Pole Map/i }))
    expect(screen.getByText('Electromechanical Mode (EM)')).toBeInTheDocument()
    expect(screen.getByText('Electrical Mode (flux)')).toBeInTheDocument()
  })

  it('switches to System tab and shows Modal Analysis header', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getByText('Modal Analysis (3rd Order)')).toBeInTheDocument()
    expect(screen.getAllByText(/Controllability/i).length).toBeGreaterThan(0)
  })

  it('switches to Theory tab and shows model equations and comparison table', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getByText(/Model Equations.*3rd Order/i)).toBeInTheDocument()
    expect(screen.getByText(/2nd Order vs 3rd Order/i)).toBeInTheDocument()
    expect(screen.getByText(/Residue Method/i)).toBeInTheDocument()
  })

  it('switches to Time Domain tab and shows fault clear slider', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Fault clear time/i)).toBeInTheDocument()
  })

  it('switches to Bifurcation tab and shows eigenvalue loci heading', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci/i)).toBeInTheDocument()
    expect(screen.getAllByText(/saddle-node/i).length).toBeGreaterThan(0)
  })

  it('switches to Phase Portrait tab and shows equilibrium labels', async () => {
    const user = userEvent.setup()
    render(<Ch2 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/δᵤ=/).length).toBeGreaterThan(0)
  })
})
