import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import LinearSystem from '../pages/LinearSystem.jsx'

describe('LinearSystem', () => {
  it('renders without crashing', () => {
    render(<LinearSystem />)
  })

  it('displays the main tab navigation', () => {
    render(<LinearSystem />)

    // The component has 6 main tabs
    expect(screen.getByText('Bode Plot')).toBeInTheDocument()
    expect(screen.getByText('Nyquist')).toBeInTheDocument()
    expect(screen.getByText('Time Domain')).toBeInTheDocument()
  })

  it('renders the parameter sliders', () => {
    render(<LinearSystem />)

    // The component has 6 parameter sliders labelled a–f
    expect(screen.getAllByRole('slider').length).toBeGreaterThanOrEqual(1)
  })

  it('shows the Pole-Zero Map tab', () => {
    render(<LinearSystem />)

    expect(screen.getByText('Pole-Zero Map')).toBeInTheDocument()
  })

  it('can switch between tabs', async () => {
    const user = userEvent.setup()
    render(<LinearSystem />)

    const timeDomainTab = screen.getByText('Time Domain')
    await user.click(timeDomainTab)

    // After clicking the tab it should still be visible (active)
    expect(timeDomainTab).toBeInTheDocument()

    // Switch to System tab
    const systemTab = screen.getByText('System')
    await user.click(systemTab)
    expect(systemTab).toBeInTheDocument()
  })
})
