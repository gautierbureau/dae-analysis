import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch5 from '../pages/ps/Ch5.jsx'

describe('Ch5 — SMIB + AVR (SEXS) Exciter Model', () => {
  it('renders the chapter header text', () => {
    render(<Ch5 />)
    expect(screen.getByText('Power Systems · Chapter 5')).toBeInTheDocument()
    expect(screen.getByText('SMIB + AVR — SEXS Exciter Model')).toBeInTheDocument()
  })

  it('renders all six parameter slider labels', () => {
    render(<Ch5 />)
    expect(screen.getByText('Ka')).toBeInTheDocument()
    expect(screen.getByText('Te')).toBeInTheDocument()
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
    expect(screen.getByText("T'd0")).toBeInTheDocument()
    expect(screen.getByText('Pm')).toBeInTheDocument()
  })

  it('renders all eight tab buttons', () => {
    render(<Ch5 />)
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bode/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Control/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows STABLE badge with default params', () => {
    render(<Ch5 />)
    expect(screen.getAllByText('STABLE').length).toBeGreaterThan(0)
  })

  it('defaults to Pole Map tab and shows eigenvalue mode labels', () => {
    render(<Ch5 />)
    expect(screen.getAllByText(/EM mode/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Field mode/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Exciter mode/i).length).toBeGreaterThan(0)
  })

  it('switches to System tab and shows controllability info', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getAllByText(/Controllability/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Observability/i).length).toBeGreaterThan(0)
  })

  it('switches to Bifurcation tab and shows Eigenvalue Loci heading', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci.*AVR Gain Sweep/i)).toBeInTheDocument()
  })

  it('switches to Time Domain tab and shows duration slider', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Duration/i)).toBeInTheDocument()
    expect(screen.getAllByText(/No AVR/i).length).toBeGreaterThan(0)
  })

  it('switches to Control tab and shows sub-panel buttons', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Control/i }))
    expect(screen.getByRole('button', { name: /Pole Placement/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /LQR/i })).toBeInTheDocument()
    expect(screen.getByText(/Desired Closed-Loop Poles/i)).toBeInTheDocument()
  })

  it('switches to Theory tab and shows block diagram and equations', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getAllByText(/SEXS/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/Signal Flow Block Diagram/i)).toBeInTheDocument()
    expect(screen.getAllByText(/AVR can destabilise/i).length).toBeGreaterThan(0)
  })

  it('switches to Bode tab and shows frequency response labels', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Bode/i }))
    expect(screen.getAllByText(/Transfer function/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/open-loop/i).length).toBeGreaterThan(0)
  })

  it('switches to Phase Portrait tab and shows equilibrium annotation', async () => {
    const user = userEvent.setup()
    render(<Ch5 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
  })
})
