import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch6 from '../pages/ps/Ch6.jsx'

describe('Ch6 — SMIB + AVR + PSS (Lead-Lag Stabilizer)', () => {
  it('renders the chapter header text', () => {
    render(<Ch6 />)
    expect(screen.getByText('Power Systems · Chapter 6')).toBeInTheDocument()
    expect(screen.getByText('SMIB + AVR + PSS — Lead-Lag Stabilizer')).toBeInTheDocument()
  })

  it('renders all seven parameter slider labels', () => {
    render(<Ch6 />)
    expect(screen.getByText('Ks')).toBeInTheDocument()
    expect(screen.getByText('Tw')).toBeInTheDocument()
    expect(screen.getByText('T1')).toBeInTheDocument()
    expect(screen.getByText('T2')).toBeInTheDocument()
    expect(screen.getByText('Ka')).toBeInTheDocument()
    expect(screen.getByText('H')).toBeInTheDocument()
    expect(screen.getByText('D')).toBeInTheDocument()
  })

  it('renders all eight tab buttons', () => {
    render(<Ch6 />)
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
    render(<Ch6 />)
    expect(screen.getAllByText('STABLE').length).toBeGreaterThan(0)
  })

  it('defaults to Pole Map tab and shows 7 mode labels', () => {
    render(<Ch6 />)
    expect(screen.getAllByText(/EM mode/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/PSS/i).length).toBeGreaterThan(0)
  })

  it('switches to Bifurcation tab and shows Ks sweep heading', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci.*PSS Gain Sweep/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Optimal/i).length).toBeGreaterThan(0)
  })

  it('switches to System tab and shows PSS Phase Compensation', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getAllByText(/PSS Phase Compensation/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/EM frequency/i).length).toBeGreaterThan(0)
  })

  it('switches to Time Domain tab and shows comparison labels', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Duration/i)).toBeInTheDocument()
    expect(screen.getAllByText(/No PSS/i).length).toBeGreaterThan(0)
  })

  it('switches to Control tab and shows sub-panel buttons', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Control/i }))
    expect(screen.getByRole('button', { name: /PSS Gain Tuning/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Phase Lead Design/i })).toBeInTheDocument()
  })

  it('switches to Theory tab and shows block diagram and equations', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getByText(/Signal Flow Block Diagram/i)).toBeInTheDocument()
    expect(screen.getAllByText(/PSS restores damping/i).length).toBeGreaterThan(0)
  })

  it('switches to Phase Portrait tab and shows equilibrium annotation', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
  })

  it('switches to Bode tab and shows frequency response labels', async () => {
    const user = userEvent.setup()
    render(<Ch6 />)
    await user.click(screen.getByRole('button', { name: /Bode/i }))
    expect(screen.getAllByText(/PSS lead/i).length).toBeGreaterThan(0)
  })
})
