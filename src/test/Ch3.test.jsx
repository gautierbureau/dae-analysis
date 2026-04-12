import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch3 from '../pages/ps/Ch3.jsx'

describe('Ch3 — 6th Order Salient-Pole Model', () => {
  it('renders the chapter header text', () => {
    render(<Ch3 />)
    expect(screen.getByText('Power Systems · Chapter 3')).toBeInTheDocument()
    expect(screen.getByText('SMIB Full Model — 6th Order (Salient Pole)')).toBeInTheDocument()
  })

  it('renders all seven parameter slider labels', () => {
    render(<Ch3 />)
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
    expect(screen.getByText("X''d")).toBeInTheDocument()
    expect(screen.getByText("X''q")).toBeInTheDocument()
    expect(screen.getByText("T''d0")).toBeInTheDocument()
    expect(screen.getByText("T''q0")).toBeInTheDocument()
    expect(screen.getByText('Pm')).toBeInTheDocument()
  })

  it('renders all six tab buttons', () => {
    render(<Ch3 />)
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows STABLE badge with default params', () => {
    render(<Ch3 />)
    expect(screen.getByText('STABLE')).toBeInTheDocument()
  })

  it('defaults to Pole Map tab and shows Six Eigenvalues panel', () => {
    render(<Ch3 />)
    expect(screen.getByText('Six Eigenvalues — Mode Inventory')).toBeInTheDocument()
    expect(screen.getByText('Electromechanical (EM)')).toBeInTheDocument()
  })

  it('switches to System tab and shows Modal Analysis heading', async () => {
    const user = userEvent.setup()
    render(<Ch3 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getByText('Modal Analysis — 6th Order')).toBeInTheDocument()
    expect(screen.getByText(/Stiffness and Time-Scale/i)).toBeInTheDocument()
  })

  it('switches to Theory tab and shows model equations', async () => {
    const user = userEvent.setup()
    render(<Ch3 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getByText(/6th Order Model/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Stiffness/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/Model Reduction Rationale/i)).toBeInTheDocument()
  })

  it('switches to Time Domain tab and shows fault clear slider', async () => {
    const user = userEvent.setup()
    render(<Ch3 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Fault clear time/i)).toBeInTheDocument()
  })

  it('switches to Bifurcation tab and shows sub-transient loci heading', async () => {
    const user = userEvent.setup()
    render(<Ch3 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci.*Sub-Transient/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Sub-transient/i).length).toBeGreaterThan(0)
  })

  it('switches to Phase Portrait tab and shows equilibrium label', async () => {
    const user = userEvent.setup()
    render(<Ch3 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
  })
})
