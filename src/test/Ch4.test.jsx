import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch4 from '../pages/ps/Ch4.jsx'

describe('Ch4 — TGOV1 Governor Model', () => {
  it('renders the chapter header text', () => {
    render(<Ch4 />)
    expect(screen.getByText('Power Systems · Chapter 4')).toBeInTheDocument()
    expect(screen.getByText('SMIB + Governor — TGOV1 Simplified')).toBeInTheDocument()
  })

  it('renders all six parameter slider labels', () => {
    render(<Ch4 />)
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
    expect(screen.getByText('Xs')).toBeInTheDocument()
    expect(screen.getByText("E'")).toBeInTheDocument()
    expect(screen.getByText('R')).toBeInTheDocument()
    expect(screen.getByText('Tg')).toBeInTheDocument()
  })

  it('renders all seven tab buttons', () => {
    render(<Ch4 />)
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Control/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows STABLE badge with default params', () => {
    render(<Ch4 />)
    expect(screen.getAllByText('STABLE').length).toBeGreaterThan(0)
  })

  it('defaults to Pole Map tab and shows Three Eigenvalues panel', () => {
    render(<Ch4 />)
    expect(screen.getByText('Three Eigenvalues — Governor Mode Inventory')).toBeInTheDocument()
    expect(screen.getAllByText(/Governor \/ Mechanical/i).length).toBeGreaterThan(0)
  })

  it('switches to System tab and shows Modal Analysis heading', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getByText('Modal Analysis — 3rd Order Governor')).toBeInTheDocument()
    expect(screen.getAllByText(/Stiffness and Time-Scale/i).length).toBeGreaterThan(0)
  })

  it('switches to Theory tab and shows model equations', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getAllByText(/TGOV1/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/Model Reduction Rationale/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Droop/i).length).toBeGreaterThan(0)
  })

  it('switches to Time Domain tab and shows load step slider', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Load step/i)).toBeInTheDocument()
  })

  it('switches to Bifurcation tab and shows Governor Parameter Sweep heading', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci.*Governor Parameter Sweep/i)).toBeInTheDocument()
    expect(screen.getAllByText(/governor pole/i).length).toBeGreaterThan(0)
  })

  it('switches to Control tab and shows Ackermann sub-panel', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /Control/i }))
    expect(screen.getByRole('button', { name: /Pole Placement/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /LQR/i })).toBeInTheDocument()
    expect(screen.getByText(/Desired Closed-Loop Poles/i)).toBeInTheDocument()
  })

  it('switches to Phase Portrait tab and shows equilibrium label', async () => {
    const user = userEvent.setup()
    render(<Ch4 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
  })
})
