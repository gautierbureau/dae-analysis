import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import Ch7 from '../pages/ps/Ch7.jsx'

describe('Ch7 — SMIB Forced Oscillations', () => {
  it('renders the chapter header text', () => {
    render(<Ch7 />)
    expect(screen.getByText('Power Systems · Chapter 7')).toBeInTheDocument()
    expect(screen.getByText('SMIB — Forced Oscillations')).toBeInTheDocument()
  })

  it('renders all six parameter slider labels', () => {
    render(<Ch7 />)
    expect(screen.getAllByText('H').length).toBeGreaterThan(0)
    expect(screen.getAllByText('D').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Xs').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Pm').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Af').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Ωf').length).toBeGreaterThan(0)
  })

  it('renders all seven tab buttons', () => {
    render(<Ch7 />)
    expect(screen.getByRole('button', { name: /Bode/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Time Domain/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Phase Portrait/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Nyquist/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Bifurcation/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /System/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Theory/i })).toBeInTheDocument()
  })

  it('shows STABLE badge with default params', () => {
    render(<Ch7 />)
    expect(screen.getAllByText('STABLE').length).toBeGreaterThan(0)
  })

  it('defaults to Bode tab and shows resonance and Q-factor labels', () => {
    render(<Ch7 />)
    expect(screen.getAllByText(/Resonance/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Q-factor/i).length).toBeGreaterThan(0)
  })

  it('switches to Time Domain tab and shows forced vs free labels', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /Time Domain/i }))
    expect(screen.getByText(/Duration/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Forced/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Free/i).length).toBeGreaterThan(0)
  })

  it('switches to Phase Portrait tab and shows orbit label', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /Phase Portrait/i }))
    expect(screen.getAllByText(/Forced/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/δ₀=/).length).toBeGreaterThan(0)
  })

  it('switches to Nyquist tab and shows H∞ label', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /Nyquist/i }))
    expect(screen.getAllByText(/H∞/i).length).toBeGreaterThan(0)
  })

  it('switches to Bifurcation tab and shows resonance curve heading and waterbed', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /Bifurcation/i }))
    expect(screen.getByText(/Resonance Amplitude/i)).toBeInTheDocument()
    expect(screen.getAllByText(/Waterbed/i).length).toBeGreaterThan(0)
  })

  it('switches to System tab and shows Gramian and H₂ norm labels', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /System/i }))
    expect(screen.getAllByText(/Gramian/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/H₂ norm/i).length).toBeGreaterThan(0)
  })

  it('switches to Theory tab and shows Q-factor and waterbed content', async () => {
    const user = userEvent.setup()
    render(<Ch7 />)
    await user.click(screen.getByRole('button', { name: /Theory/i }))
    expect(screen.getAllByText(/Q-factor/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/waterbed/i).length).toBeGreaterThan(0)
  })
})
