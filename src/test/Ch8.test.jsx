import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch8 from '../pages/ps/Ch8.jsx'

describe('Ch8 — Two-Machine Inter-Area Modes', () => {
  it('renders the chapter header text', () => {
    render(<Ch8 />)
    expect(screen.getByText('Power Systems · Chapter 8')).toBeInTheDocument()
    expect(screen.getByText('Two-Machine System — Inter-Area Modes')).toBeInTheDocument()
  })

  it('renders all six parameter slider labels', () => {
    render(<Ch8 />)
    expect(screen.getAllByText('H₁').length).toBeGreaterThan(0)
    expect(screen.getAllByText('H₂').length).toBeGreaterThan(0)
    expect(screen.getAllByText('D₁').length).toBeGreaterThan(0)
    expect(screen.getAllByText('D₂').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Xtie').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Ptie').length).toBeGreaterThan(0)
  })

  it('renders all seven tab buttons', () => {
    render(<Ch8 />)
    expect(screen.getByRole('button', { name: /Pole Map/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Control/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows STABLE badge with default params', () => {
    render(<Ch8 />)
    expect(screen.getAllByText('STABLE').length).toBeGreaterThan(0)
  })

  it('defaults to Pole Map tab and shows inter-area mode label', () => {
    render(<Ch8 />)
    expect(screen.getAllByText(/Inter-area/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/COI/i).length).toBeGreaterThan(0)
  })

  it('switches to Time Domain tab and shows machine labels', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getAllByText(/Machine 1/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Machine 2/i).length).toBeGreaterThan(0)
    expect(screen.getByText(/Duration/i)).toBeInTheDocument()
  })

  it('switches to Phase Portrait tab and shows relative angle label', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/δ₁₂/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/inter-area/i).length).toBeGreaterThan(0)
  })

  it('switches to Bifurcation tab and shows Xtie sweep heading', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Eigenvalue Loci.*Xtie Sweep/i)).toBeInTheDocument()
  })

  it('switches to System tab and shows mode shapes and participation labels', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getAllByText(/Mode Shape/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Participation/i).length).toBeGreaterThan(0)
  })

  it('switches to Control tab and shows sub-panel buttons', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /Control/i }))
    expect(screen.getByRole('button', { name: /Pole Placement/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /LQR/i })).toBeInTheDocument()
  })

  it('switches to Theory tab and shows inter-area and participation factors text', async () => {
    const user = userEvent.setup()
    render(<Ch8 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getAllByText(/inter-area/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/[Pp]articipation/i).length).toBeGreaterThan(0)
  })
})
